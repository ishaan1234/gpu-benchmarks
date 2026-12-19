"""CPU validation of selection rules and the Slurm wrapper."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bench import selected
from kernels.gpu import l4_choice


class TestExtended(unittest.TestCase):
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
            self.assertEqual(calls,["upload.py --check","--parsable --wait --gpus=1 run.sbatch --extended",
                                    "upload.py 1234","upload.py --check",
                                    "--parsable --wait --gpus=2 run.sbatch nccl","upload.py 1234"])


if __name__=="__main__":
    unittest.main()
