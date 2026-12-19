"""Paired DDP optimizer steps on synthetic dense and sparse workloads."""
import copy
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from kernels.distributed import GradientExchange


def adaptive():
    return GradientExchange(block_size=64, min_saving=.30, dense_skip_steps=15,
                            allow_reordering=True, fused_mask=True)


def training_case(device, sparse, rounds=24):
    # Equal parameter count in the two workloads. Keep every bucket FP32.
    cuda = device.type=="cuda"
    width = 2048 if cuda else 128
    torch.manual_seed(81)
    layer = (torch.nn.Embedding(width*width//64,64) if sparse else
             torch.nn.Linear(width,width,bias=False)).to(device)
    args = dict(device_ids=[device.index]) if cuda else {}
    models = [DDP(copy.deepcopy(layer),**args) for _ in range(2)]
    state = adaptive()
    if not state.register(models[1]):
        raise RuntimeError("DDP exchange hook unavailable")
    optimizers = [torch.optim.SGD(m.parameters(),lr=.01) for m in models]
    torch.manual_seed(52+dist.get_rank())
    batches = []
    for _ in range(6):
        if sparse:
            n = layer.num_embeddings
            ids = torch.randperm(n,device=device)[:max(1,n//100)]
            batches.append((ids, torch.randn(len(ids),64,device=device)))
        else:
            batches.append((torch.randn(64,width,device=device),
                            torch.randn(64,width,device=device)))

    def step(j,i):
        x,target = batches[i%len(batches)]
        opt = optimizers[j]
        opt.zero_grad(set_to_none=True)
        loss = (models[j](x)-target).square().mean()
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(4):
        torch.testing.assert_close(step(0,i),step(1,i),atol=0,rtol=0)
    before = vars(state.stats).copy()
    times = [[],[]]
    for i in range(rounds):
        losses = [None,None]
        for j in ((0,1) if i%2==0 else (1,0)):
            dist.barrier()
            if cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            losses[j] = step(j,i+4)
            if cuda:
                torch.cuda.synchronize()
            ms = torch.tensor([(perf_counter()-start)*1000],dtype=torch.float64,device=device)
            dist.all_reduce(ms,op=dist.ReduceOp.MAX)
            times[j].append(ms.item())
        torch.testing.assert_close(*losses,atol=0,rtol=0)
    for a,b in zip(models[0].parameters(),models[1].parameters(),strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    a,b = map(median,times)
    delta = {k:v-before[k] for k,v in vars(state.stats).items()}
    return dict(case="embedding_sgd" if sparse else "linear_sgd",stock_ms=a,
                adaptive_ms=b,adaptive_speedup=a/b,stock_samples_ms=times[0],
                adaptive_total_speedup=sum(times[0])/sum(times[1]),
                adaptive_samples_ms=times[1],steps=rounds,**delta)
