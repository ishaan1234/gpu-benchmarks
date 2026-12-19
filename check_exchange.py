"""Verify collective order and sparse fallback with two CPU Gloo processes."""
import os
os.environ["TRITON_INTERPRET"]="1"
from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from exchange import exchange


def worker(rank, url):
    dist.init_process_group("gloo",rank=rank,world_size=2,init_method=url)
    try:
        for active in (0,3,64):
            x = torch.zeros(64,64)
            x[rank:rank+active] = rank+1
            ref, raw = exchange(x,False)
            got, packed = exchange(x,True)
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
            fused, size = exchange(x,"fused")
            assert size==packed
            torch.testing.assert_close(fused,ref,rtol=0,atol=0)
            assert (packed<raw)==(active<64)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker,args=((Path(tmp)/"store").as_uri(),),nprocs=2)
    print("Two-rank checks passed")
