"""Compare pinned CUDA Samples kernels, without importing the sample programs."""
import argparse
import ast
import ctypes as ct
from pathlib import Path
from statistics import median
from urllib.request import urlopen

BASE = "0ec046d5e99d7214cc8e9fbac2cc1e66f3019878"
REVS = {"parallelReduction":"b3defc86ecaf34669b15a811c518cd21167943ce",
        "parallelHistogram":"27f45b74587b1ba1f8528498c2f0d72b5f66c81c"}
CACHE = Path(".cache/cuda-samples")


def sources(fetch=False):
    kernels = {}
    for name,rev in REVS.items():
        for commit in (BASE,rev):
            path = CACHE/commit/(name+".py")
            if fetch:
                owner = "NVIDIA" if commit==BASE else "ishaan1234"
                url = (f"https://raw.githubusercontent.com/{owner}/cuda-samples/{commit}/"
                       f"python/2_CoreConcepts/{name}/{name}.py")
                path.parent.mkdir(parents=True,exist_ok=True)
                with urlopen(url,timeout=45) as page:
                    path.write_bytes(page.read())
            mod = ast.parse(path.read_text(encoding="utf-8"))
            key = "REDUCTION_KERNEL" if name=="parallelReduction" else "HISTOGRAM_KERNELS"
            kernels[name,commit] = next(ast.literal_eval(node.value) for node in mod.body
                if isinstance(node,(ast.Assign,ast.AnnAssign)) and
                getattr(node.target if isinstance(node,ast.AnnAssign) else node.targets[0],"id",None)==key)
    return kernels


def checked(result):
    status,*rest = result
    if int(status):
        raise RuntimeError(str(status))
    return rest[0] if rest else None


def compile_cuda(source,arch):
    from cuda.bindings import nvrtc as nv
    prog = checked(nv.nvrtcCreateProgram(source.encode(),b"sample.cu",0,[],[]))
    try:
        opts = [f"--gpu-architecture=sm_{arch}".encode()]
        status, = nv.nvrtcCompileProgram(prog,len(opts),opts)
        if int(status):
            log = b" " * checked(nv.nvrtcGetProgramLogSize(prog))
            checked(nv.nvrtcGetProgramLog(prog,log))
            raise RuntimeError(log.decode())
        cubin = b" " * checked(nv.nvrtcGetCUBINSize(prog))
        checked(nv.nvrtcGetCUBIN(prog,cubin))
        return cubin
    finally:
        checked(nv.nvrtcDestroyProgram(prog))


def launch_fn(kernel,x,y,blocks,threads,shared):
    from cuda.bindings import driver
    import torch
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    values = (ct.c_void_p(x.data_ptr()),ct.c_void_p(y.data_ptr()),ct.c_int(x.numel()))
    args = (ct.c_void_p*3)(*(ct.addressof(v) for v in values))
    def run():
        # Retain tensors and argument storage while reusing this launch.
        _ = x,y,values
        checked(driver.cuLaunchKernel(kernel,blocks,1,1,threads,1,1,shared,stream,
                                      ct.addressof(args),0))
    return run


def timed(ops):
    import torch
    samples = [[] for _ in ops]
    for op in ops:
        for _ in range(5):
            op()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    for i in range(18):
        for j in range(len(ops)):
            k = (j+i)%len(ops)
            events[0].record()
            for _ in range(20):
                ops[k]()
            events[1].record()
            events[1].synchronize()
            samples[k].append(events[0].elapsed_time(events[1])/20)
    return samples


def compare(report,modules):
    import torch
    from cuda.bindings import driver
    def fn(name,rev,symbol):
        return checked(driver.cuModuleGetFunction(modules[name,rev],symbol.encode()))
    name = "parallelReduction"
    original,updated = [fn(name,r,"reduce_sum") for r in (BASE,REVS[name])]
    for n,t in [(3,3),(33,33),(65,65),(96,96),(1003,63),(12347,192),
                (1<<20,256),(10000003,256),(1<<24,512)]:
        # Integral FP32 inputs keep every partial below the exact integer limit.
        x = torch.randint(0,2,(n,),device="cuda",dtype=torch.int32).float()
        if n<20000:
            x.fill_(1)
        expected = x.sum(dtype=torch.float64).item()
        def build(kernel):
            buf,ops = x,[]
            while buf.numel()>1:
                grid = (buf.numel()+t-1)//t
                out = x.new_empty(grid)
                ops.append(launch_fn(kernel,buf,out,grid,t,4*t))
                buf = out
            def run():
                for op in ops:
                    op()
            run()
            return run,buf.item()
        a,old = build(original)
        b,new = build(updated)
        if new!=expected:
            raise AssertionError((n,t,new,expected))
        row = dict(case=name,n=n,threads=t,expected=expected,original=old,updated=new)
        if t==256 or t==512:
            if old!=expected:
                raise AssertionError(row)
            u,v = timed([a,b])
            row.update(original_ms=median(u),updated_ms=median(v),speedup=median(u)/median(v),
                       original_samples=u,updated_samples=v)
        report.add(row)
    name = "parallelHistogram"
    kernels = [fn(name,rev,"histogram_"+s) for rev,s in
               [(BASE,"global"),(BASE,"privatized"),(REVS[name],"warp")]]
    for n,bins in [(1,1),(31,4),(33,256),(10000000,256),(10000003,4),(10000003,1)]:
        x = torch.randint(0,bins,(n,),device="cuda",dtype=torch.uint8)
        target = torch.bincount(x.long(),minlength=256).int()
        y = torch.empty(256,device="cuda",dtype=torch.int32)
        ops = []
        for kernel in kernels:
            launch = launch_fn(kernel,x,y,min((n+255)//256,1024),256,0)
            def run(call=launch):
                y.zero_()
                call()
            run()
            torch.testing.assert_close(y,target,rtol=0,atol=0)
            ops.append(run)
        row = dict(case=name,n=n,bins=bins,correct=True)
        if n>=10000000:
            a,b,c = timed(ops)
            row.update(global_ms=median(a),privatized_ms=median(b),warp_ms=median(c),
                       vs_global=median(a)/median(c),vs_privatized=median(b)/median(c),
                       global_samples=a,privatized_samples=b,warp_samples=c)
        report.add(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--compile-only",action="store_true")
    parser.add_argument("--output",default="results/samples")
    args = parser.parse_args()
    kernels = sources(args.fetch)
    if args.fetch:
        return
    if args.compile_only:
        for arch in (75,89):
            for key,src in kernels.items():
                print(key,arch,len(compile_cuda(src,arch)))
        return
    import torch
    from cuda.bindings import driver
    from report import Report,configure
    configure()
    torch.empty(1,device="cuda")
    arch = "".join(map(str,torch.cuda.get_device_capability()))
    modules = {k:checked(driver.cuModuleLoadData(compile_cuda(src,arch))) for k,src in kernels.items()}
    report = Report(args.output,args)
    report.data.update(upstream=BASE,variants=REVS)
    compare(report,modules)
    report.finish()


if __name__=="__main__":
    main()
