"""Verify collective order and sparse fallback with two CPU Gloo processes."""
import os
os.environ["TRITON_INTERPRET"]="1"
import torch
import torch.distributed as dist
from exchange import exchange, launch_pair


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
    launch_pair(worker)
    print("Two-rank checks passed")
