"""CPU-only validation of the mathematical paths without running timing loops."""
import os
os.environ["TRITON_INTERPRET"]="1"
import torch
from bench import case, check


if __name__=="__main__":
    torch.manual_seed(242)
    torch.set_num_threads(1)
    for name in ("residual_rmsnorm","swiglu","mlp","gemm"):
        for rows,width in [(3,17),(33,64)]:
            print(name,rows,width,check(*case(name,rows,width,"cpu")))
    print("combined",check(*case("mlp",33,35,"cpu"),mode="gemm"))
    print("partial tile group",check(*case("gemm",271,79,"cpu")))
    print("aligned",check(*case("gemm",128,128,"cpu")))
    for name in ("swiglu","mlp"):
        print(name,"packed",check(*case(name,33,35,"cpu"),mode="packed"))
    from kernels._triton_mask import activity_mask
    for width in (32,64,128,256):
        x = torch.zeros(19*width+1)
        x[width-1] = -0.
        x[width] = float("nan")
        x.view(torch.int32)[5*width+1] = 1
        x[-1] = -1.
        mask = activity_mask(x,width)
        assert mask.nonzero().flatten().tolist() == [0,1,5,19]
    print("bitwise mask and tails passed")
