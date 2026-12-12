import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import nnls
import neural
from core import mask_unsupported
SEED = 20261201


def decoder(panel,adult,expanded):
    A = np.nan_to_num(panel['A'].copy(),nan=0.5)
    classes = list(panel['classes'])
    ery = classes.index('Erythroid progenitor')
    bas = classes.index('Basophil')
    shift = np.zeros(len(A),np.float32)
    if expanded:
        _,j,k=np.intersect1d(panel['ix'],adult['basophil_regions'],return_indices=True)
        if panel['supported'][bas]:
            A[j,bas]=(A[j,bas]+adult['basophils'][:,k].mean(0))/2
        # Culture-related variation is permitted only along the erythroid lineage decoder.
        e=adult['adult_erythroid'][:,panel['ix']]
        valid=np.isfinite(e)
        average=np.divide(np.where(valid,e,0).sum(0),valid.sum(0),out=A[:,ery].copy(),where=valid.sum(0)>0)
        if panel['supported'][ery]:
            shift=average-A[:,ery]
    return A,shift,ery


def encode_data(data,A,fixed,support,device,seed):
    """Compute fixed encoder and physical NNLS features on every observed region."""
    n,k=len(data['mask']),len(support)
    ed=mask_unsupported(neural.predict_encoder_decoder(fixed,data,device),support,data['sites'])
    physical=np.full((n,k),0.0,np.float32)
    features=np.zeros((n,4),np.float32)
    ok=np.isfinite(ed).all(1)
    rng=np.random.default_rng(seed)
    # A uniform sample of observed regions estimates the masked per-region log likelihood.
    index=np.zeros((n,128),np.int32)
    count=np.zeros(index.shape,np.float32)
    meth=np.zeros_like(count)
    for i,(sites,calls,m) in enumerate(zip(data['sites'],data['calls'],data['meth'])):
        cols=np.flatnonzero(calls>0)
        if not len(cols):
            continue
        x=m[cols]/calls[cols]
        w=np.sqrt(np.minimum(sites[cols],20).astype('float64'))
        B=A[cols][:,support].astype('float64')
        coefficient=nnls(B*w[:,None], x*w)[0]
        if coefficient.sum()>0:
            physical[i,support]=coefficient/coefficient.sum()
        else:
            physical[i,support]=1/sum(support)
        features[i]=[np.log1p(len(cols))/9,np.log1p(calls[cols].sum())/12,
                     np.average(abs(x-B@physical[i,support]),weights=w),
                     np.average(abs(x-B@np.nan_to_num(ed[i,support])),weights=w)]
        selected=rng.choice(cols,min(len(cols),index.shape[1]),replace=False)
        size=len(selected)
        index[i,:size]=selected
        count[i,:size]=calls[selected]
        meth[i,:size]=m[selected]
    ed=np.nan_to_num(ed).astype('float32')
    inputs=np.column_stack((ed,physical,features)).astype('float32')
    return dict(inputs=inputs,ed=ed,physical=physical,y=data['y'],ok=ok,ix=index,count=count,meth=meth,mask=data['mask'])


class BulkVAE(nn.Module):
    def __init__(self,A,shift,support,ery):
        super().__init__()
        k=A.shape[1]
        self.ery=ery
        self.register_buffer('A',torch.as_tensor(A,dtype=torch.float32))
        self.register_buffer('shift',torch.as_tensor(shift,dtype=torch.float32))
        self.register_buffer('support',torch.as_tensor(support,dtype=torch.bool))
        self.encoder=nn.Sequential(nn.Linear(2*k+4,64),nn.LayerNorm(64),nn.SiLU(),
                                   nn.Linear(64,48),nn.SiLU())
        self.location=nn.Linear(48,k)
        self.log_scale=nn.Linear(48,k)
        self.blend=nn.Linear(48,1)
        self.domain=nn.Linear(48,2)
        self.dispersion=nn.Parameter(torch.tensor(2.0))
        for layer in [self.location,self.log_scale,self.blend,self.domain]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def posterior(self,inputs):
        k=len(self.support)
        h=self.encoder(inputs)
        alpha=torch.sigmoid(self.blend(h))
        anchor=alpha*inputs[:,:k]+(1-alpha)*inputs[:,k:2*k]
        loc=(anchor+0.001).log()+0.8*torch.tanh(self.location(h))
        loc=loc-loc[:,self.support].mean(1,keepdim=True)
        scale=0.08+2*torch.sigmoid(self.log_scale(h)-0.4)
        domain=self.domain(h)
        return loc,scale,domain[:,0],0.1+torch.sigmoid(domain[:,1])

    def fractions(self,z):
        return torch.softmax(z.masked_fill(~self.support,-1.e4),dim=-1)

    def loss(self,d):
        loc,scale,u,us=self.posterior(d['inputs'])
        fractions=self.fractions(loc+scale*torch.randn_like(loc))
        nuisance=torch.sigmoid(u+us*torch.randn_like(u))
        expected=(self.A[d['ix']]*fractions[:,None,:]).sum(2)
        expected=(expected+self.shift[d['ix']]*fractions[:,self.ery,None]*nuisance[:,None]).clamp(0.002,0.998)
        # y|coverage ~ beta-binomial(mean, dispersion). Terms depending only on data cancel.
        precision=F.softplus(self.dispersion)+1
        a,b=precision*expected,precision*(1-expected)
        n,m=d['count'],d['meth']
        logp=(torch.lgamma(m+a)+torch.lgamma(n-m+b)-torch.lgamma(n+precision)
              +torch.lgamma(precision)-torch.lgamma(a)-torch.lgamma(b))
        measured=n>0
        nll=-((logp*measured).sum(1)/measured.sum(1).clamp_min(1)).mean()
        # Weak Gaussian prior on centered logits and standard-normal culture/batch coordinate.
        kl=(0.5*((scale/3).square()+(loc/3).square()-1-2*(scale/3).log()))[:,self.support].mean()
        kl_domain=0.5*(us.square()+u.square()-1-2*us.log()).mean()
        ce=-(d['y']*fractions.clamp_min(1.e-10).log()).sum(1).mean()
        tv=(self.fractions(loc)-d['y']).abs().sum(1).mean()/2
        return ce+tv+0.20*nll+0.035*kl+0.006*kl_domain


def tensors(prep):
    return {k:torch.from_numpy(v).long() if k=='ix' else torch.from_numpy(v).float()
            for k,v in prep.items() if k in ('inputs','y','ix','count','meth')}


def predict(model,prep,seed):
    model.eval()
    rng=torch.Generator().manual_seed(seed)
    with torch.no_grad():
        loc,sd,_,_=model.posterior(torch.from_numpy(prep['inputs']))
        noise=torch.randn((256,1,loc.shape[1]),generator=rng)
        draws=model.fractions(loc.unsqueeze(0)+sd.unsqueeze(0)*noise)
        mean=draws.mean(0).numpy()
        lo,hi=torch.quantile(draws,torch.tensor([.05,.95]),dim=0).numpy()
    for a in [mean,lo,hi]:
        a[~prep['ok']]=np.nan
    return mean,lo,hi


def train(prep,A,shift,support,ery):
    torch.manual_seed(SEED)
    model=BulkVAE(A,shift,support,ery)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.007)
    t=tensors(prep)
    eligible=torch.from_numpy(np.flatnonzero(prep['ok'] & (prep['y'][:,~support].sum(1)<1.e-6)))
    assert len(eligible)>100
    history=[]
    for epoch in range(32):
        model.train()
        idx=eligible[torch.randperm(len(eligible))]
        loss_sum=0
        for rows in idx.split(128):
            loss=model.loss({k:v[rows] for k,v in t.items()})
            if not torch.isfinite(loss):raise RuntimeError('Non-finite VAE objective')
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3)
            optimizer.step()
            loss_sum+=float(loss.detach())*len(rows)
        history.append(loss_sum/len(idx))
    return model,history
