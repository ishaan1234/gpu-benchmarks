"""Two-rank FP32 comparison including mask union, packing and reconstruction."""
import argparse
from datetime import timedelta
from pathlib import Path
import tempfile
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from report import configure, Report


def exchange(x, compressed):
    # Preserve the original input for repeated trials on both paths.
    result = x.clone()
    control = 0
    if compressed:
        if compressed == "fused":
            from kernels._triton_mask import activity_mask
            mask = activity_mask(result,result.size(1))
        else:
            mask = result.view(torch.int32).ne(0).any(1).to(torch.uint8)
        dist.all_reduce(mask,op=dist.ReduceOp.MAX)
        control = mask.numel()
        idx = mask.nonzero().flatten()
        if idx.numel()==0:
            return result,control
        if idx.numel()*result.size(1)*4+control < result.numel()*4*.9:
            active = result.index_select(0,idx)
            active.div_(dist.get_world_size())
            dist.all_reduce(active)
            result.index_copy_(0,idx,active)
            return result,control+active.numel()*4
    result.div_(dist.get_world_size())
    dist.all_reduce(result)
    return result,control+result.numel()*4


def measure(x, use_mask):
    dist.barrier()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(5):
        exchange(x,use_mask)
    torch.cuda.synchronize()
    elapsed = torch.tensor([(perf_counter()-start)*200],device=x.device,dtype=torch.float64)
    dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
    return elapsed.item()


def launch_pair(worker, *args):
    # Single node only. Both subprocesses share a fresh, private store path.
    with tempfile.TemporaryDirectory(prefix="gpu-pair-") as tmp:
        url = (Path(tmp).resolve()/"store").as_uri()
        mp.spawn(worker,args=(url,*args),nprocs=2,join=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    args = parser.parse_args()
    count = torch.cuda.device_count()
    print(f"PyTorch {torch.__version__}, visible GPUs={count}, NCCL available={dist.is_nccl_available()}",flush=True)
    if count<2 or not dist.is_nccl_available():
        raise RuntimeError("Need two visible GPUs and NCCL-enabled PyTorch on one node")
    launch_pair(worker,args)


def worker(local,url,args):
    torch.cuda.set_device(local)
    configure()
    print(f"Rank {local} initializing NCCL on {torch.cuda.get_device_name(local)}",flush=True)
    dist.init_process_group("nccl",init_method=url,rank=local,world_size=2,
                            timeout=timedelta(minutes=3))
    try:
        probe = torch.tensor([local+1],device="cuda")
        dist.all_reduce(probe)
        if probe.item()!=3:
            raise RuntimeError("NCCL startup sum failed")
        print(f"Rank {local} passed NCCL startup",flush=True)
        if local==0:
            report = Report(args.output,args)
        for percent in (1,10,50,100):
            print(f"Rank {local} checking {percent}% activity",flush=True)
            torch.manual_seed(242+local)
            x = torch.randn(65536,64,device="cuda",dtype=torch.float32)
            x[torch.rand(x.size(0),device=x.device) >= percent/100] = 0
            ref,raw = exchange(x,False)
            got,packed = exchange(x,True)
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
            fused, fused_bytes = exchange(x,"fused")
            torch.testing.assert_close(fused,ref,rtol=0,atol=0)
            if fused_bytes != packed:
                raise RuntimeError("Fused mask changed collective size")
            modes = (False,True,"fused")
            for _ in range(3):
                for mode in modes:
                    exchange(x,mode)
            times = [[],[],[]]
            for i in range(12):
                # Balance each mode's position and predecessor across ranks.
                order = (0,1,2) if i%2 else (2,1,0)
                start = i%3
                for j in order[start:]+order[:start]:
                    times[j].append(measure(x,modes[j]))
            a,b,c = map(median,times)
            if local==0:
                report.add(dict(active_percent_per_rank=percent,stock_ms=a,masked_ms=b,
                                fused_ms=c,fused_speedup=a/c,mask_gain=b/c,
                                speedup=a/b,raw_collective_bytes=raw,
                                masked_collective_bytes=packed,stock_samples_ms=times[0],
                                masked_samples_ms=times[1],fused_samples_ms=times[2]))
        if local==0:
            report.finish()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
