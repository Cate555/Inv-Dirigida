"""Fit a blood model on one partition, or replay frozen weights on simulated test mixtures."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"models"))
import core
import neural
import variational
from packed import packed
from region_transformer import BloodRegionTransformer
from ensembles import blend


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def restore(model, folder, key):
    weights=read(folder/"weights"/(key+".npz"))
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return model.eval()


def encoder(panel):
    return neural.EncoderDecoder(len(panel["ix"]),list(panel["classes"]))


def decoder(panel, adult):
    A=panel["adult_A"] if adult else np.nan_to_num(panel["A"],nan=0.5)
    shift=panel["adult_shift"] if adult else np.zeros(len(A),np.float32)
    return A,shift,panel["supported"],list(panel["classes"]).index("Erythroid progenitor")


def training_pool(folder):
    paths=sorted((folder/"ED_training").glob("block_*.npz"))
    if len(paths)!=60:
        raise ValueError("The ED pool requires all 60 blocks")
    # The six arrays per block are a lossless sparse representation in original row order.
    output={}
    offset=0
    for p in paths:
        d=read(p)
        n,r=map(int,d["shape"])
        if not output:
            output={k:np.zeros((60*n,r),np.int16) for k in ("sites","calls","meth")}
            output["y"]=np.zeros((60*n,d["truth"].shape[1]),np.float32)
        idx=np.cumsum(d["delta"],dtype=np.int64)-1
        for k in ("sites","calls","meth"):
            output[k][offset:offset+n].reshape(-1)[idx]=d[k]
        output["y"][offset:offset+n]=d["truth"]
        offset+=n
    if offset!=36000:
        raise ValueError("Incomplete ED pool")
    return output


def attention_fit(panel, d, params, seed, device):
    torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed)
    model=BloodRegionTransformer(panel["A"],panel["supported"],params["width"],params["heads"]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=params["lr"],weight_decay=params["decay"])
    inputs=tuple(torch.as_tensor(d[k],device=device) for k in ("meth","calls","sites"))
    y=torch.as_tensor(d["y"],device=device)
    use=torch.as_tensor(np.flatnonzero(d["y"][:,~panel["supported"]].sum(1)<1e-6),device=device)
    for epoch in range(params["epochs"]):
        order=use[torch.randperm(len(use),device=device,generator=rng)]
        for rows in order.split(params["batch"]):
            counts,region=packed(tuple(x.index_select(0,rows) for x in inputs),params["training_region_limit"],rng)
            hidden=torch.rand(counts[0].shape,device=device,generator=rng)<params["random_hidden"]
            p=model(*counts,visible=~hidden,region_index=region)
            loss=model.training_loss(p,y[rows],*counts,hidden,detection_weight=params["detection_loss_weight"],
                                     reconstruction_weight=params["reconstruction_loss_weight"],region_index=region)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True)
            opt.step()
        print(f"epoch {epoch+1}/{params['epochs']}",flush=True)
    return model


def refit(folder, panel, recipe, args):
    if args.model=="ED":
        d=training_pool(folder)
        model,_,_=neural.train_encoder_decoder(d,None,panel["A"],list(panel["classes"]),args.device,
                              seed=recipe["ED_seed"],fixed_epochs=recipe["ED_chosen_epoch"])
    elif args.model=="XAttn":
        params=json.loads((ROOT/"metadata/xattn_protocol.json").read_text())
        d=read(folder/"training.npz")
        model=attention_fit(panel,d,params,args.seed,args.device)
    else:
        d=read(folder/"training.npz")
        d["mask"]=np.arange(len(d["y"]))
        A,shift,supported,ery=decoder(panel,args.model=="adult_bulk_vae")
        fixed=restore(encoder(panel),folder,"ED").to(args.device)
        prepared=variational.encode_data(d,A,fixed,supported,args.device,variational.SEED)
        model,_=variational.train(prepared,A,shift,supported,ery)
    out=ROOT/"refits"/folder.name
    out.mkdir(parents=True,exist_ok=True)
    tag=f"{args.model}_{args.seed}" if args.model=="XAttn" else args.model
    np.savez_compressed(out/(tag+".npz"),**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    print(out/(tag+".npz"))


def replay(folder,panel,recipe,args):
    d=read(folder/(args.dataset+".npz"))
    expected=read(ROOT/"inputs/blood"/(args.dataset+".npz"))
    np.testing.assert_array_equal(d["y"],expected["truth"])
    n=len(d["y"]) if args.limit is None else min(len(d["y"]),args.limit)
    d={k:v[:n] for k,v in d.items()}
    d["mask"]=np.arange(n)
    supported=panel["supported"]
    fixed=restore(encoder(panel),folder,"ED").to(args.device)
    est={"encoder_decoder":core.mask_unsupported(neural.predict_encoder_decoder(fixed,d,args.device),supported,d["sites"])}
    A=panel["A"][:,supported].astype(np.float64)
    V=panel["variance"][:,supported].astype(np.float64)
    params=recipe["BRM"]
    bayes=core.ReadMixture(A,V,lam=params["lam"],temper=params["temper"],outlier=params["outlier"])
    out={m:np.full((n,len(supported)),np.nan) for m in ("BRM","NNLS_reproducible")}
    for i,(s,c,m) in enumerate(zip(d["sites"],d["calls"],d["meth"])):
        measured=(s>0)&(c>0)&np.isfinite(A).all(axis=1)
        x=np.divide(m,c,out=np.zeros(len(c)),where=c>0)
        b=bayes.fit(s[measured],c[measured],m[measured],np.flatnonzero(measured))
        nn=core.codex_nnls(A,x,np.where(np.isfinite(A).all(axis=1),s,0).astype(float))
        for key,f in (("NNLS_reproducible",nn),("BRM",None if b is None else b["alpha"])):
            if f is not None:
                out[key][i]=0
                out[key][i,supported]=f
    est.update(out)
    est["encoder_BRM_consensus"]=blend(est,{"encoder_decoder":.5,"BRM":.5})
    params=json.loads((ROOT/"metadata/xattn_protocol.json").read_text())
    seeds=[]
    with torch.no_grad():
        for seed in params["seeds"]:
            mod=BloodRegionTransformer(panel["A"],supported,params["width"],params["heads"])
            mod=restore(mod,folder,"XAttn_"+str(seed)).to(args.device)
            chunks=[]
            for j in range(0,n,32):
                counts=[torch.as_tensor(d[k][j:j+32],device=args.device) for k in ("meth","calls","sites")]
                chunks.append(mod(*counts).cpu().numpy())
            seeds.append(np.concatenate(chunks))
    est["blood_region_transformer"]=np.mean(seeds,axis=0,dtype=np.float64)
    for kind in ("bulk_vae","adult_bulk_vae"):
        A,shift,supported,ery=decoder(panel,kind=="adult_bulk_vae")
        model=restore(variational.BulkVAE(A,shift,supported,ery),folder,kind)
        prep=variational.encode_data(d,A,fixed,supported,args.device,variational.SEED+3)
        est[kind]=variational.predict(model,prep,variational.SEED+2)[0]
    for method,values in est.items():
        np.testing.assert_allclose(values,expected[method][:n],atol=3e-5,rtol=2e-5,equal_nan=True,err_msg=method)
    print(f"Verified {len(est)} methods on {n} held-out mixtures in {args.dataset}.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["replay","fit"])
    p.add_argument("--partition",choices=["outer_fold1","outer_fold2","outer_fold3","final"],default="outer_fold1")
    p.add_argument("--dataset",choices=["outer_fold1","outer_fold2","outer_fold3","GSE35069_independent_study","GSE184269_unseen_donors"])
    p.add_argument("--model",choices=["ED","XAttn","bulk_vae","adult_bulk_vae"],default="ED")
    p.add_argument("--seed",type=int,choices=[41,73,109],default=41)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    if args.limit is not None and args.limit<1:
        p.error("--limit must be positive")
    if args.dataset is None:
        args.dataset=args.partition if args.partition!="final" else "GSE184269_unseen_donors"
    folder=ROOT/"training"/args.partition
    panel=read(folder/"panel.npz")
    recipe=json.loads((folder/"fit.json").read_text())
    torch.set_num_threads(4)
    if args.mode=="fit":
        refit(folder,panel,recipe,args)
    else:
        replay(folder,panel,recipe,args)


if __name__=="__main__":
    main()

