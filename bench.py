"""Paired FP32 PyTorch and custom Triton runs, with mandatory gradient checks."""
import argparse
import math
from statistics import median
import torch
from torch.nn import functional as F
from kernels.norm import ResidualNorm
from kernels.gate import Gate
from report import Report, configure


def case(name, rows, width, device):
    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=device, dtype=torch.float32)*scale).requires_grad_()

    def norm(native, x, r, w):
        if native:
            return ResidualNorm.apply(x, r, w, 1e-6)
        return F.rms_norm(x+r, (width,), w, 1e-6)

    def gate(native, packed):
        a,b = packed.chunk(2,-1)
        if native:
            return Gate.apply(a,b)
        return F.silu(a)*b

    if name == "residual_rmsnorm":
        inputs = (rand(rows,width),rand(rows,width),rand(width))
        fn = norm
    elif name == "swiglu":
        inputs = (rand(rows,2*width),)
        fn = gate
    elif name == "mlp":
        scale = 1/math.sqrt(width)
        inputs = (rand(rows,width),rand(rows,width),rand(width),
                  rand(4*width,width,scale=scale),rand(width,2*width,scale=scale))
        def fn(native,x,r,w,up,down):
            hidden = norm(native,x,r,w)
            return F.linear(gate(native,F.linear(hidden,up)),down)
    else:
        raise ValueError(name)
    grad = torch.randn(rows,width,device=device)/math.sqrt(rows)

    def forward(native):
        with torch.no_grad():
            return fn(native,*inputs)

    def train(native):
        y = fn(native,*inputs)
        return (y.detach(),*torch.autograd.grad(y,inputs,grad))

    return forward,train


def check(forward,train):
    errors = []
    for a,b in zip((forward(False),*train(False)),(forward(True),*train(True)),strict=True):
        torch.testing.assert_close(a,b,rtol=2e-4,atol=3e-5,equal_nan=False)
        errors.append(float((a-b).abs().max()))
    return max(errors[:2]),max(errors[2:])


def measure(fn, rounds, inner):
    # Both implementations are warmed up before timing. Alternate the order.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(5):
        fn(False)
        fn(True)
    torch.cuda.synchronize()
    samples = [[],[]]
    peaks = [0,0]
    for i in range(rounds):
        for j in ((0,1) if i%2==0 else (1,0)):
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            events[0].record()
            for _ in range(inner):
                fn(bool(j))
            events[1].record()
            events[1].synchronize()
            samples[j].append(events[0].elapsed_time(events[1])/inner)
            peaks[j] = max(peaks[j],torch.cuda.max_memory_allocated()-base)
    a,b = map(median,samples)
    return dict(torch_ms=a,triton_ms=b,speedup=a/b,torch_peak_bytes=peaks[0],
                triton_peak_bytes=peaks[1],torch_samples_ms=samples[0],triton_samples_ms=samples[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    configure()
    report = Report(args.output,args)
    for name in ("residual_rmsnorm","swiglu","mlp"):
        shapes = [(256,512)] if args.quick else (
            [(512,512),(2048,1024)] if name=="mlp" else [(256,768),(2048,1024),(4096,4096)])
        for rows,width in shapes:
            fwd,train = case(name,rows,width,"cuda")
            err,grad_err = check(fwd,train)
            info = dict(case=name,rows=rows,width=width,output_error=err,gradient_error=grad_err)
            if args.check_only:
                report.add(info)
                continue
            for phase,fn in (("inference",fwd),("forward_backward",train)):
                stats = measure(fn,6 if args.quick else 20,3 if args.quick else 10)
                report.add(dict(**info,phase=phase,**stats))
    report.finish()


if __name__=="__main__":
    main()
