"""CPU-only validation of the mathematical paths without running timing loops."""
import os
os.environ["TRITON_INTERPRET"]="1"
import torch
from bench import case, check


if __name__=="__main__":
    torch.manual_seed(242)
    torch.set_num_threads(1)
    for name in ("residual_rmsnorm","swiglu","mlp"):
        for rows,width in [(3,17),(33,64)]:
            print(name,rows,width,check(*case(name,rows,width,"cpu")))
