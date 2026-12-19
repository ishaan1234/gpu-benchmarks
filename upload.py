"""Publish a completed job without changing the submit directory's Git state."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

REPO = "ishaan1234/gpu-benchmarks"
BRANCH = "refs/heads/results"
ROOT = Path(__file__).resolve().parent


class GitFailure(RuntimeError):
    def __init__(self, command, stderr):
        message = stderr.decode(errors="replace").lower()
        self.retry = False
        categories = [
            (("read only", "read-only", "write access", "permission to ", "403"),
             "GitHub denied write access. Check the account, repository permissions or deploy key."),
            (("publickey", "public key"), "SSH key authentication failed. Check ssh -T git@github.com."),
            (("authentication failed", "could not read username", "could not read password", "401"),
             "HTTPS authentication failed. Check your credential helper or gh auth status."),
            (("not found", "could not read from remote"),
             "The repository or results branch could not be read with this account."),
            (("host key verification",), "SSH host key verification failed."),
            (("gh013", "gh006", "protected branch", "pre-receive hook declined"),
             "GitHub branch rules rejected the update."),
            (("gh007",), "GitHub rejected a private commit email."),
            (("shallow update",), "The server rejected a shallow history."),
            (("ssl certificate", "certificate verification"), "TLS certificate verification failed."),
            (("could not resolve", "timed out", "connection refused", "network is unreachable"),
             "Cannot reach GitHub from this node."),
            (("no space left", "quota exceeded"), "Local storage or quota exhausted."),
        ]
        if any(s in message for s in ("non-fast-forward", "fetch first", "cannot lock ref", "stale info")):
            detail = "Another job changed the branch."
            self.retry = True
        else:
            detail = next((reason for patterns,reason in categories
                           if any(p in message for p in patterns)), None)
            if not detail:
                codes = re.findall(r"gh\d{3}|http \d{3}", message)
                detail = "Unclassified Git error. Run git push --dry-run origin origin/results:refs/heads/results"
                if codes:
                    detail += " (" + codes[0].upper() + ")"
        super().__init__(f"git {command} failed. {detail}")


def git(cwd, *args, data=None, index=None, gh=False):
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(name, None)
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    if index:
        env["GIT_INDEX_FILE"] = str(index)
    config = ["-c", "user.name=GPU benchmark uploader",
              "-c", "user.email=benchmark@users.noreply.github.com"]
    if gh:
        config += ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]
    proc = subprocess.run(["git", *config, *args],
                          cwd=cwd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=40, env=env)
    if proc.returncode:
        # Git errors can contain credentials or private host paths.
        raise GitFailure(args[0], proc.stderr)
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


def publish(remote, job, reports, *, root=ROOT, gh=False):
    # Keep the checkout's credentials and SSH configuration. Each writer owns
    # its index and fetches an explicit commit without touching FETCH_HEAD.
    with TemporaryDirectory(prefix="gpu-upload-") as scratch:
        def run(*args, data=None):
            return git(root,*args,index=Path(scratch)/"index",gh=gh,data=data)

        for attempt in range(4):
            parent = run("ls-remote","--exit-code",remote,BRANCH).split()[0]
            run("fetch","-q","--no-tags","--no-write-fetch-head",remote,parent)
            if job is None:
                run("push","--dry-run",remote,parent+":"+BRANCH)
                print("Git push dry run passed. No report uploaded.")
                return
            prefix = "runs/" + job
            run("read-tree", parent)
            existing = run("ls-tree", parent, "--", prefix)
            for name, payload in reports.items():
                blob = run("hash-object", "-w", "--stdin", data=payload)
                run("update-index", "--add", "--cacheinfo", "100644", blob, prefix+"/"+name)
            tree = run("write-tree")
            if existing:
                if tree == run("rev-parse", parent+"^{tree}"):
                    return
                raise ValueError("A different report already exists for job " + job)
            commit = run("commit-tree", tree, "-p", parent, "-m", "Archive GPU job "+job)
            try:
                run("push", "-q", remote, commit+":"+BRANCH)
                return
            except GitFailure as error:
                # Another job may have pushed between fetch and push.
                if attempt == 3 or not error.retry:
                    raise
                time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job",nargs="?")
    parser.add_argument("--check",action="store_true",help="Check Git access without uploading")
    parser.add_argument("--gh",action="store_true",help="Use GitHub CLI credentials over HTTPS")
    args = parser.parse_args()
    if args.check == bool(args.job):
        parser.error("Specify either --check or a job ID")
    reports = {} if args.check else read_reports(ROOT, args.job)
    remote = git(ROOT, "remote", "get-url", "--push", "origin")
    allowed = {prefix+REPO+suffix for prefix in ("https://github.com/", "git@github.com:",
               "ssh://git@github.com/") for suffix in ("", ".git")}
    if remote not in allowed:
        raise ValueError("Expected the personal gpu-benchmarks repository as origin")
    args.gh = args.gh or subprocess.run(
        ["git","config","--local","--bool","--get","gpuBenchmarks.useGh"],
        cwd=ROOT, capture_output=True, text=True).stdout.strip() == "true"
    if args.gh:
        local_bin = Path.home()/".local"/"share"/"gpu-benchmarks"/"bin"
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH","")
        if not shutil.which("gh"):
            raise ValueError("GitHub CLI is not on PATH")
        remote = "https://github.com/"+REPO+".git"
    publish(remote, args.job, reports, gh=args.gh)
    if args.check:
        return
    print(f"Archived at https://github.com/{REPO}/tree/results/runs/{args.job}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print("Upload failed:", error, file=sys.stderr)
        sys.exit(1)
