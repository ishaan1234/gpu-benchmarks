#!/usr/bin/env bash
# Interactive login-node helper. Never called by a compute job.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ -x .venv/bin/python ]] || { echo "Run bash setup.sh first."; exit 1; }
[[ $# -le 1 && ${1:-0} =~ ^[0-9]+$ ]] || { echo "Usage: bash login.sh [JOB_ID]"; exit 1; }
export PATH="$HOME/.local/share/gpu-benchmarks/bin:$PATH"
if ! command -v gh >/dev/null; then
    [[ $(uname -sm) == "Linux x86_64" ]] || { echo "Install GitHub CLI (gh) first."; exit 1; }
    echo "Installing GitHub CLI in your local user directory."
    bin="$HOME/.local/share/gpu-benchmarks/bin"
    mkdir -p "$bin"
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/cli.tar.gz" "$tmp/gh"; rmdir "$tmp"' EXIT
    curl --fail --silent --show-error --location --proto '=https' --retry 2 \
        https://github.com/cli/cli/releases/download/v2.108.0/gh_2.108.0_linux_amd64.tar.gz \
        -o "$tmp/cli.tar.gz"
    echo "09e70fd99387e52be0194131aafbac111d3404970ccc0a936f77654bba5f691e  $tmp/cli.tar.gz" | sha256sum -c -
    tar -xOzf "$tmp/cli.tar.gz" gh_2.108.0_linux_amd64/bin/gh > "$tmp/gh"
    install -m 700 "$tmp/gh" "$bin/gh"
fi
if ! gh auth status --hostname github.com --active >/dev/null 2>&1; then
    echo "Open the URL and enter the one-time code in your browser. Keep the code private."
    gh auth login --hostname github.com --git-protocol https --web
fi
if [[ $(gh api repos/ishaan1234/gpu-benchmarks --jq '.permissions.push') != true ]]; then
    echo "The active GitHub account needs write access to ishaan1234/gpu-benchmarks." >&2
    exit 1
fi
.venv/bin/python upload.py --gh --check
git config --local gpuBenchmarks.useGh true
if [[ $# == 1 ]]; then
    .venv/bin/python upload.py --gh "$1"
fi
