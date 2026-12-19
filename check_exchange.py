"""Verify collective order and sparse fallback with two CPU Gloo processes."""
import os
os.environ["TRITON_INTERPRET"]="1"
import torch
import torch.distributed as dist
from exchange import exchange, launch_pair
from training import adaptive, training_case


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
        policy = adaptive()
        for i in range(17):
            x = torch.zeros(64,64)
            if i==0 and rank==1:
                x.fill_(1.)
            x[rank] = 2.
            ref,raw = exchange(x,False)
            got,size = exchange(x,policy)
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
            assert size>raw if i==0 else size==raw if i<16 else size<raw
        for n in (4096,4097,4100):
            x = torch.randn(n)
            if n==4100 and rank:
                x[::2] = 0
            got,size = exchange(x,"dense")
            ref,raw = exchange(x,False)
            torch.testing.assert_close(got,ref,atol=0,rtol=0)
            assert (size<raw)==(n==4096)
        for sparse in (True,False):
            row = training_case(torch.device("cpu"),sparse,rounds=18)
            assert row["compressed" if sparse else "bypassed"]>0
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    launch_pair(worker)
    print("Two-rank checks passed")
