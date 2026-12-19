"""Run with colab run --gpu T4 t4_samples.py or as a private Kaggle GPU script."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

REV = "51829bc6da1d95e3f654675f24e498a962e7ded8"
URL = f"https://raw.githubusercontent.com/ishaan1234/gpu-benchmarks/{REV}/"


def run():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a T4 GPU runtime before running this comparison.")
    name = torch.cuda.get_device_name(0)
    print("Assigned GPU",name,flush=True)
    if "T4" not in name.split() or torch.cuda.get_device_capability(0)!=(7,5):
        raise RuntimeError("This run requires a T4. Change the runtime accelerator.")
    output = Path(tempfile.mkdtemp(prefix="t4-results-",dir=Path.cwd()))/"report"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for filename in ("cuda_compare.py","report.py"):
            with urlopen(URL+filename,timeout=60) as response:
                (root/filename).write_bytes(response.read())
        deps = root/"deps"
        subprocess.run([sys.executable,"-m","pip","install","--quiet","--target",str(deps),
                        "cuda-bindings==12.9.4","nvidia-cuda-nvrtc-cu12==12.8.93"],check=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(deps)
        lib = deps/"nvidia/cuda_nvrtc/lib"
        env["LD_LIBRARY_PATH"] = str(lib)+":"+env.get("LD_LIBRARY_PATH","")
        env["GIT_CEILING_DIRECTORIES"] = str(root.parent)
        for args in (["--fetch"],["--output",str(output)]):
            subprocess.run([sys.executable,"cuda_compare.py",*args],cwd=root,env=env,check=True)
    result = output/"results.json"
    data = json.loads(result.read_text())
    if not data["complete"] or data["gpu"]!=name or len(data["rows"])!=15:
        raise RuntimeError("Incomplete report or unexpected GPU")
    data["commit"] = REV
    result.write_text(json.dumps(data,indent=2)+"\n")
    print("Report",result)
    for row in data["rows"]:
        if "speedup" in row or "vs_global" in row:
            print({k:v for k,v in row.items() if "samples" not in k})
    return result


if __name__=="__main__":
    run()
