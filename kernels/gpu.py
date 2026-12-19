"""Shape-specific choices from NVIDIA L4 jobs 55974391 and 55975663."""
from importlib.util import find_spec

import torch


def l4_choice(op, rows, width, backward):
    if op == "norm":
        return (rows,width) in {(256,768),(2048,1024),(4096,4096)}
    if op == "gate":
        return (rows,width)==(4096,4096) or (not backward and (rows,width)==(2048,1024))
    return False


def use_kernel(policy, op, x, *others):
    if policy is True:
        return True
    if policy is False:
        return False
    if policy != "auto":
        raise ValueError("Expected True, False or 'auto'")
    if (not x.is_cuda or x.ndim<2 or x.numel()==0 or torch.version.hip
            or torch.cuda.get_device_name(x.device) != "NVIDIA L4"):
        return False
    backward = torch.is_grad_enabled() and any(t.requires_grad for t in (x,*others))
    return l4_choice(op,x.numel()//x.shape[-1],x.shape[-1],backward)


def gpu_mm(a,b):
    """Opt into tiled GEMM for compatible NVIDIA tensors, otherwise use torch.mm."""
    def supported(x):
        return (type(x) in (torch.Tensor,torch.nn.Parameter) and x.layout==torch.strided
                and x.dtype==torch.float32 and x.ndim==2 and x.numel()>0
                and not x.is_neg() and (x.is_contiguous() or x.T.is_contiguous())
                and max(x.stride())<2**31 and x.numel()<2**30)
    if (a.is_cuda and a.device==b.device and not torch.version.hip and supported(a)
            and supported(b) and a.size(1)==b.size(0) and a.size(0)*b.size(1)<2**30
            and not torch.is_autocast_enabled("cuda") and find_spec("triton") is not None
            and torch.cuda.get_device_capability(a.device)[0]>=8):
        from ._triton_mm import Matmul
        return Matmul.apply(a,b)
    return torch.mm(a,b)


class StaticReplay:
    """Capture a zero-argument CUDA function with fixed input/output storage.

    Keep the input tensors alive. Copy new values into the same buffers on the
    capture device before calling. Outputs are overwritten by the next replay.
    Warmup and capture execute the function, so avoid side effects and updates.
    """
    def __init__(self, fn):
        self.device = torch.cuda.current_device()
        self.fn = fn
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.output = fn()

    def __call__(self):
        if torch.cuda.current_device()!=self.device:
            raise RuntimeError("Replay on the capture device")
        self.graph.replay()
        return self.output
