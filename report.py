"""Shared metadata and atomic incremental JSON results."""
import csv
import json
import os
from pathlib import Path
import subprocess
import torch
import triton


def configure():
    if os.environ.get("TRITON_INTERPRET")=="1" or not torch.cuda.is_available():
        raise RuntimeError("CUDA hardware required. Use sbatch run.sbatch on a Slurm cluster.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(242)


class Report:
    def __init__(self, folder, args):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        rev = subprocess.run(["git","rev-parse","HEAD"], capture_output=True, text=True)
        self.data = dict(commit=rev.stdout.strip(), job=os.getenv("SLURM_JOB_ID"),
                         torch=str(torch.__version__), triton=triton.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                         capability=torch.cuda.get_device_capability(), tf32=False,
                         seed=242, options=vars(args), complete=False, rows=[])
        print(json.dumps(self.data), flush=True)
        self.save()

    def save(self):
        path = self.folder/"results.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, allow_nan=False)+"\n")
        tmp.replace(path)

    def add(self, row):
        print(json.dumps(row), flush=True)
        self.data["rows"].append(row)
        self.save()

    def finish(self):
        rows = self.data["rows"]
        with (self.folder/"results.csv").open("w", newline="") as f:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        self.data["complete"] = True
        self.save()
        print("Reports written to", self.folder, flush=True)
