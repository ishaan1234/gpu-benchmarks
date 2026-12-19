"""CPU validation of selection rules and the Slurm wrapper."""
import json
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bench import selected
from kernels.gpu import l4_choice
from report import Report


class TestExtended(unittest.TestCase):
    def test_mixed_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Report.__new__(Report)
            report.folder = Path(tmp)
            report.data = dict(complete=False,rows=[
                dict(case="exchange",dense_bytes=99),
                dict(case="linear_sgd",steps=24)])
            report.finish()
            with (Path(tmp)/"results.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[1]["steps"],"24")
            self.assertEqual(rows[0]["dense_bytes"],"99")
            self.assertTrue(json.loads((Path(tmp)/"results.json").read_text())["complete"])

    def test_results(self):
        for job in ("55974391","55975663"):
            cmd = ["git","show",f"origin/results:runs/{job}/results.json"]
            data = json.loads(subprocess.check_output(cmd))
            self.assertEqual(data["gpu"],"NVIDIA L4")
            checked=0
            for r in data["rows"]:
                if r["case"]=="mlp":
                    continue
                op = "norm" if r["case"]=="residual_rmsnorm" else "gate"
                use = l4_choice(op,r["rows"],r["width"],r["phase"]=="forward_backward")
                self.assertEqual(use, r["speedup"]>1)
                checked+=1
            self.assertEqual(checked,12)
        with patch("torch.cuda.get_device_name",return_value="NVIDIA L4"):
            self.assertEqual(selected("mlp",2048,1024,"auto","forward_backward"),"norm")
            self.assertEqual(selected("swiglu",2048,1024,"auto","forward_backward"),"stock")
        with patch("torch.cuda.get_device_name",return_value="NVIDIA H100"):
            self.assertEqual(selected("swiglu",4096,4096,"auto","inference"),"stock")

    def test_mock_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"submit.sh").write_bytes(Path("submit.sh").read_bytes())
            (root/".venv/bin").mkdir(parents=True)
            for file,script in [(".venv/bin/python",'echo "$@" >> calls'),
                                ("sbatch",'echo "$@" >> calls; echo 1234')]:
                (root/file).write_text("#!/bin/bash\n"+script+"\n")
                (root/file).chmod(0o700)
            # Test only with local stubs. An absolute path to bash runs submit.sh.
            (root/"bash").symlink_to("/bin/bash")
            (root/"dirname").symlink_to("/usr/bin/dirname")
            subprocess.run(["/bin/bash","submit.sh","all"],cwd=root,check=True,
                           env={**os.environ,"PATH":tmp})
            calls=(root/"calls").read_text().splitlines()
            self.assertEqual(calls,["upload.py --check","--parsable --wait run.sbatch --extended",
                                    "upload.py 1234","upload.py --check",
                                    "--parsable --wait nccl.sbatch","upload.py 1234"])

    def test_allocation(self):
        for script, request in [("run.sbatch","--gpus=1"),("nccl.sbatch","--gres=gpu:2")]:
            header = Path(script).read_text().split("set -euo pipefail")[0].splitlines()
            self.assertEqual([line for line in header if "--gpus" in line or "--gres" in line],
                             [f"#SBATCH {request}"])
            self.assertIn("#SBATCH --nodes=1",header)
        self.assertIn("exec bash run.sbatch nccl",Path("nccl.sbatch").read_text())

    def test_nccl_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"run.sbatch").write_text('echo "launched $1"\n')
            control = root/"scontrol"
            control.write_text('#!/bin/bash\necho "ReqTRES=cpu=4,gres/gpu=2"\n'
                               'echo "AllocTRES=cpu=4,gres/gpu=$GRANT,gres/gpu:l4=$GRANT"\n')
            control.chmod(0o700)
            for count in ("1","2"):
                env = dict(os.environ,PATH=tmp+":/usr/bin:/bin",GRANT=count,
                           SLURM_SUBMIT_DIR=tmp,SLURM_JOB_ID="55982806",
                           SLURM_JOB_GPUS="2" if count=="1" else "2,3")
                result = subprocess.run(["/bin/bash","nccl.sbatch"],env=env,
                                        capture_output=True,text=True)
                self.assertEqual(result.returncode,2 if count=="1" else 0)
                self.assertEqual("launched nccl" in result.stdout,count=="2")

    def test_failed_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"submit.sh").write_bytes(Path("submit.sh").read_bytes())
            (root/".venv/bin").mkdir(parents=True)
            for name,body in [(".venv/bin/python",'echo "$@" >> calls'),
                              ("sbatch","echo '1234;cluster'; exit 7"),
                              ("sacct","echo FAILED")]:
                path = root/name
                path.write_text("#!/bin/bash\n"+body+"\n")
                path.chmod(0o700)
            (root/"gpu-1234.out").write_text("NCCL startup failed\n")
            def run(*args):
                return subprocess.run(["/bin/bash","submit.sh",*args],cwd=root,
                                      env={**os.environ,"PATH":tmp+":/usr/bin:/bin"},
                                      capture_output=True,text=True)
            result = run("nccl")
            self.assertEqual(result.returncode,7)
            self.assertIn("NCCL startup failed",result.stderr)
            self.assertIn("FAILED",result.stderr)
            self.assertIn("NCCL startup failed",run("diagnose","1234","2345").stdout)
            self.assertEqual(run("diagnose","../bad").returncode,2)
            self.assertEqual((root/"calls").read_text().splitlines(),["upload.py --check"])


if __name__=="__main__":
    unittest.main()
