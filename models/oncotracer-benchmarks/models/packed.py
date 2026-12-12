import torch


def packed(counts, limit, generator):
    m,c,s = counts
    visible = (c > 0) & (s > 0)
    keys = torch.rand(c.shape, device=c.device, generator=generator).masked_fill(~visible,-1)
    region = keys.topk(min(limit,c.shape[1]), dim=1, sorted=False).indices
    return tuple(v.gather(1, region) for v in counts), region
