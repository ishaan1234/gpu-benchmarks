"""Paired FP32 PyTorch and custom Triton runs, with mandatory gradient checks."""
import argparse
import math
from statistics import median
import torch
from torch.nn import functional as F
from kernels.norm import ResidualNorm
from kernels.gate import Gate, PackedGate
from kernels.gpu import StaticReplay, use_kernel, l4_choice
from kernels._triton_mm import Matmul
from report import Report, configure


def case(name, rows, width, device):
    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=device, dtype=torch.float32)*scale).requires_grad_()

    def norm(native, x, r, w):
        if native in ("gemm","packed") or use_kernel(native,"norm",x,r,w):
            return ResidualNorm.apply(x, r, w, 1e-6)
        return F.rms_norm(x+r, (width,), w, 1e-6)

    def gate(native, packed):
        if native=="packed":
            return PackedGate.apply(packed)
        a,b = packed.chunk(2,-1)
        if native == "gemm" or use_kernel(native,"gate",a,b):
            return Gate.apply(a,b)
        return F.silu(a)*b

    if name == "residual_rmsnorm":
        inputs = (rand(rows,width),rand(rows,width),rand(width))
        fn = norm
    elif name == "swiglu":
        inputs = (rand(rows,2*width),)
        fn = gate
    elif name == "gemm":
        inputs = (rand(rows,width),rand(width,width,scale=1/math.sqrt(width)))
        def fn(native,x,w):
            return Matmul.apply(x,w.T) if native else F.linear(x,w)
    elif name == "mlp":
        scale = 1/math.sqrt(width)
        inputs = (rand(rows,width),rand(rows,width),rand(width),
                  rand(4*width,width,scale=scale),rand(width,2*width,scale=scale))
        def fn(native,x,r,w,up,down):
            hidden = norm(native,x,r,w)
            if native == "gemm":
                return Matmul.apply(gate(native,Matmul.apply(hidden,up.T)),down.T)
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


def check(forward,train,mode=True):
    errors = []
    for a,b in zip((forward(False),*train(False)),(forward(mode),*train(mode)),strict=True):
        torch.testing.assert_close(a,b,rtol=2e-4,atol=3e-5,equal_nan=False)
        errors.append(float((a-b).abs().max()))
    return max(errors[:2]),max(errors[2:])


def measure(fn, rounds, inner, graphs=False):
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
    return dict(torch_ms=a,triton_ms=b,speedup=a/b,torch_peak_bytes=None if graphs else peaks[0],
                triton_peak_bytes=None if graphs else peaks[1],torch_samples_ms=samples[0],triton_samples_ms=samples[1])


def paired(fn,mode,graphs):
    def run(candidate):
        return fn(mode if candidate else False)
    if not graphs:
        return run
    replay = [StaticReplay(lambda j=j: run(j)) for j in (False,True)]
    for j in (0,1):
        expected = run(j)
        for _ in range(2):
            torch.testing.assert_close(replay[j](),expected,rtol=2e-4,atol=3e-5)
    return lambda candidate: replay[int(candidate)]()


def selected(name,rows,width,mode,phase):
    if name=="gemm":
        return "gemm"
    ops = []
    for op in (["norm","gate"] if name=="mlp" else ["gate" if name=="swiglu" else "norm"]):
        d = width*2 if op=="gate" and name=="mlp" else width
        if mode!="auto" or (torch.cuda.get_device_name()=="NVIDIA L4" and
                            l4_choice(op,rows,d,phase=="forward_backward")):
            ops.append(op)
    if mode=="gemm":
        ops.append("gemm")
    if mode=="packed":
        ops[ops.index("gate")] = "packed_gate"
    return "+".join(ops) or "stock"


def verify_replay():
    x = torch.ones((65,64),device="cuda")
    w = torch.ones((64,67),device="cuda")
    replay = StaticReplay(lambda: Matmul.apply(x,w))
    for value in (1.,-2.,0.):
        x.fill_(value)
        torch.testing.assert_close(replay(),x@w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--extended",action="store_true",help="Add GEMM, dispatch and graph comparisons")
    args = parser.parse_args()
    configure()
    report = Report(args.output,args)
    if args.extended:
        verify_replay()
    names = ["residual_rmsnorm","swiglu","mlp"]
    if args.extended:
        names.append("gemm")
    for name in names:
        shapes = [(256,768)] if args.quick else (
            [(512,512),(2048,1024)] if name=="mlp" else [(256,768),(2048,1024),(4096,4096)])
        if name=="gemm" and not args.quick:
            shapes = [(513,769),(2048,1024),(4096,4096)]
        for rows,width in shapes:
            fwd,train = case(name,rows,width,"cuda")
            modes = [True]
            if args.extended and name!="gemm":
                modes.append("auto")
                if name in ("swiglu","mlp"):
                    modes.append("packed")
                if name=="mlp":
                    modes.append("gemm")
            for mode in modes:
                err,grad_err = check(fwd,train,mode)
                info = dict(case=name,rows=rows,width=width,output_error=err,gradient_error=grad_err,
                            variant="forced" if mode is True else mode)
                for phase,fn in (("inference",fwd),("forward_backward",train)):
                    eager = {}
                    for graphs in ([False,True] if args.extended and mode in (True,"packed") else [False]):
                        run = paired(fn,mode,graphs)
                        stats = {} if args.check_only else measure(run,6 if args.quick else 20,
                                                                   3 if args.quick else 10,graphs)
                        if not graphs:
                            eager = stats
                        report.add(dict(**info,phase=phase,graphs=graphs,
                                        kernels=selected(name,rows,width,mode,phase),
                                        stock_replay_gain=eager["torch_ms"]/stats["torch_ms"] if graphs and stats else None,
                                        candidate_replay_gain=eager["triton_ms"]/stats["triton_ms"] if graphs and stats else None,
                                        **stats))
                        del run
    report.finish()


if __name__=="__main__":
    main()
