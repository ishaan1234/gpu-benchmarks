"""Publish a completed job without changing the submit directory's Git state."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

REPO = "ishaan1234/gpu-benchmarks"
BRANCH = "refs/heads/results"
ROOT = Path(__file__).resolve().parent


def git(cwd, *args, data=None):
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(name, None)
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never",
               GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=10")
    proc = subprocess.run(["git", "-c", "user.name=GPU benchmark uploader",
                           "-c", "user.email=benchmark@users.noreply.github.com", *args],
                          cwd=cwd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=40, env=env)
    if proc.returncode:
        # Git errors can contain credentials or private host paths.
        raise RuntimeError("git " + args[0] + " failed")
    return proc.stdout.decode().strip()


def read_reports(root, job):
    if not re.fullmatch(r"[0-9]{1,24}", job):
        raise ValueError("Expected a numeric Slurm job ID")
    folder = root / "results" / job
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Refusing a linked results directory")
    reports = {}
    for name in ("results.json", "results.csv"):
        path = folder / name
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 8*1024*1024:
            raise ValueError("Missing, linked, empty or oversized " + name)
        reports[name] = path.read_bytes()
    meta = json.loads(reports["results.json"])
    if (not isinstance(meta,dict) or meta.get("complete") is not True
            or meta.get("job") != job or not meta.get("rows")):
        raise ValueError("Report is incomplete or belongs to another job")
    return reports


def publish(remote, job, reports):
    # Build the commit from a disposable index. Never checkout remote content.
    with TemporaryDirectory(prefix="gpu-upload-") as scratch:
        git(scratch, "init", "-q")
        git(scratch, "remote", "add", "archive", remote)
        for attempt in range(4):
            git(scratch, "fetch", "-q", "--no-tags", "--depth=1", "archive", BRANCH)
            parent = git(scratch, "rev-parse", "FETCH_HEAD")
            prefix = "runs/" + job
            git(scratch, "read-tree", parent)
            existing = git(scratch, "ls-tree", parent, "--", prefix)
            for name, payload in reports.items():
                blob = git(scratch, "hash-object", "-w", "--stdin", data=payload)
                git(scratch, "update-index", "--add", "--cacheinfo", "100644", blob, prefix+"/"+name)
            tree = git(scratch, "write-tree")
            if existing:
                if tree == git(scratch, "rev-parse", parent+"^{tree}"):
                    return
                raise ValueError("A different report already exists for job " + job)
            commit = git(scratch, "commit-tree", tree, "-p", parent, "-m", "Archive GPU job "+job)
            try:
                git(scratch, "push", "-q", "archive", commit+":"+BRANCH)
                return
            except RuntimeError:
                # Another job may have pushed between fetch and push.
                if attempt == 3:
                    raise
                time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    args = parser.parse_args()
    reports = read_reports(ROOT, args.job)
    remote = git(ROOT, "remote", "get-url", "--push", "origin")
    allowed = {prefix+REPO+suffix for prefix in ("https://github.com/", "git@github.com:",
               "ssh://git@github.com/") for suffix in ("", ".git")}
    if remote not in allowed:
        raise ValueError("Expected the personal gpu-benchmarks repository as origin")
    publish(remote, args.job, reports)
    print(f"Archived at https://github.com/{REPO}/tree/results/runs/{args.job}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print("Upload failed:", error, file=sys.stderr)
        sys.exit(1)
