# GPU benchmarks for Slurm clusters

Compare PyTorch eager execution with custom Triton kernels using identical synthetic FP32 inputs. This checkout contains both kernels, so it does not need another GitHub repository. Completed jobs automatically publish their two reports to the [results branch](https://github.com/ishaan1234/gpu-benchmarks/tree/results). No datasets or model checkpoints are needed.

## First run

Use a login shell with GitHub SSH access. Choose a writable directory on shared storage with room for the CUDA wheels and their cache. Automatic uploads require write access and publish reports publicly.

```bash
cd /path/to/shared/workspace
git clone git@github.com:ishaan1234/gpu-benchmarks.git
cd gpu-benchmarks
# Load Python or uv using your cluster’s module system if needed.
bash setup.sh
sbatch run.sbatch --quick
squeue -u "$USER"
```

For HTTPS with an existing Git credential helper, clone https://github.com/ishaan1234/gpu-benchmarks.git instead. Never embed a token in a command. Setup installs PyTorch 2.8.0 with CUDA 12.8, Triton 3.4 and NumPy in a local virtual environment. Use a shell with package download access. The job runs from the checkout and uses the existing environment without network access.

The script requests one GPU, four CPU cores, 16 GB of host RAM, and at most 15 minutes. It uses your default Slurm account. When required, add `--account=ACCOUNT --qos=QOS` before the script name, using your allocation's actual values. Check your Slurm cluster documentation for partition names, GPU types and resource limits.

## Run both suites after setup

From the login shell in this checkout, keep the shell connected while running

```bash
git pull --ff-only && bash submit.sh all
```

The wrapper checks GitHub push access, waits for the single-GPU extended job and uploads its reports. After success it submits the two-GPU NCCL exchange on one node and uploads that job separately. Each job has a 15-minute limit, plus queue time. Run just the second job with `bash submit.sh nccl`.

Use `bash submit.sh --extended --quick` for a smaller run or `bash submit.sh --extended --check-only` for correctness without timing. The extended suite compares synthetic inference and forward/backward passes. It does not measure training convergence.

* `forced` runs the custom kernels. Graph rows capture both implementations and report each one's eager time divided by replay time. Graph memory figures are omitted because allocations persist across replays.
* `auto` selects RMSNorm and SwiGLU independently by L4 shape and phase. Unprofiled cases use stock PyTorch. The `kernels` column records the choice.
* `packed` writes both SwiGLU gradient halves into one contiguous projection gradient. Compare with `forced` for the same shape, phase and graph setting. The MLP keeps PyTorch linear layers in both variants.
* The standalone `gemm` case includes uneven dimensions. The MLP `gemm` variant adds custom FP32 matrix multiplication to both linear layers. Compare against the eager forced MLP to isolate its contribution.

## Other jobs

Run `bash submit.sh samples` for one GPU. This fetches pinned NVIDIA CUDA Samples
sources and two proposed changes on the login node, then compiles for SM75
and SM89 before submission. It installs CUDA Python bindings in a separate
cache. The job compiles again for the allocated GPU. Check the report's
GPU name before attributing any results to a T4 or L4.

The reduction comparison checks odd and non-power-of-two blocks, then times
all reduction stages for conventional block sizes. Histogram rows compare
warp aggregation against both global and shared-memory atomics. Each timing
has 18 samples of 20 launches or launch sequences in rotating order.
Histogram timings include clearing the bins. Timings exclude compilation,
allocation, verification and data generation. The harness launches extracted
CUDA kernels through the driver and does not run the full Python sample apps.

Submit only the jobs you want. Each line below is a separate allocation.

```bash
sbatch run.sbatch --check-only              # GPU correctness on all shapes
sbatch run.sbatch                           # full single-GPU sweep
sbatch nccl.sbatch                         # two GPUs on one node
```

Use an eligible partition only if your allocation supports it. The CUDA kernels are JIT compiled for the allocated GPU. A missing CUDA device or interpreter mode fails the GPU runner. There is no CPU fallback for reported GPU timings.

## Automatic GitHub uploads

For first-time authentication on the login node, run `bash login.sh`. To recover an existing job in the same step, run `bash login.sh 123456` with your actual job ID. No job is resubmitted. The helper installs a checksum-verified GitHub CLI in your user directory on Linux x86-64 if missing, uses browser authentication when needed, checks repository write permission and runs a dry-run push. It records a preference for GitHub CLI authentication in this checkout's local Git configuration. To return to the original Git credentials run `git config --local --unset gpuBenchmarks.useGh`.

Keep the device code private. [GitHub CLI authentication](https://cli.github.com/manual/gh_auth_login) can store a token in a local file when a system credential store is unavailable. Use your own private account on the cluster. The login-shell wrapper checks upload access before requesting GPUs. Direct sbatch jobs cannot prompt for login.

Standard `sbatch run.sbatch` commands submit and return. The job then uploads after successful completion, including quick, check-only and NCCL jobs. This requires GitHub network access and noninteractive Git write access from the compute node. Only `results.json` and `results.csv` are committed, under `runs/JOB_ID/` on the separate results branch. Reports include the job ID, code commit, GPU model, software versions, options and measurements. Logs stay local. Do not put tokens or private keys in the scripts.

If GitHub credentials or internet access are only available on the login node, submit **instead** using one of these commands and keep the shell open. This disables the compute-node upload, waits for Slurm and uploads from the calling shell.

```bash
bash submit.sh --quick
bash submit.sh
bash submit.sh nccl
```

If a push fails, the benchmark's local files are preserved. Retry even after disconnecting, without another GPU allocation. Use the original job ID.

```bash
.venv/bin/python upload.py 123456
```

Identical retries do not duplicate commits. Conflicting job IDs are rejected. Concurrent jobs retry without force-pushing. The uploader uses a temporary Git index and publishes only to ishaan1234/gpu-benchmarks. A private origin using an SSH host alias or a URL containing credentials is rejected. To keep a run entirely local, use `GPU_AUTOUPLOAD=0 sbatch run.sbatch`.

## Results

Replace 123456 with the job ID printed by sbatch.

```bash
job=123456
tail -n 30 "gpu-$job.out"
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
cat "results/$job/results.csv"
```

The log includes GPU and driver details and the archive URL on successful upload from the compute node. JSON is saved after each case. Only successful runs have `complete: true` and a CSV. A failed correctness assertion stops that job. Results and the virtual environment are ignored on main. For a failed run, inspect the log before resubmitting. Use `scancel "$job"` to stop a pending or running job.

### Single GPU

* Residual addition plus RMSNorm, SwiGLU using a packed last dimension, and a feed-forward block with both operations and two linear projections. Both paths use PyTorch for the linear projections.
* Compares inference outputs, training outputs, input gradients and parameter gradients before timing, using absolute tolerance 3e-5 and relative tolerance 2e-4. No quantization or TF32. Compare paired results on the same GPU.
* Five warmups per implementation. Alternating order with CUDA events, medians of 20 samples with ten calls each. Quick mode runs one smaller shape per case and six samples of three calls. Peak bytes measure extra live allocations tracked by PyTorch above the starting allocation. First compilation, optimizer updates and data loading are outside timing.
* Speedup is stock milliseconds divided by candidate milliseconds. Values below one favor stock. Microbenchmarks cannot establish end-to-end training speed or accuracy.

### Two GPUs

To inspect earlier jobs without submitting or uploading anything, run `bash submit.sh diagnose JOB_ID` with one or more numeric job IDs. The wrapper prints Slurm accounting and the last 60 lines of each local job log. A failed wait also prints diagnostics automatically. Logs stay on the cluster. Check for private details before sharing them.

The NCCL job spawns two processes with a temporary file store on one node, one process per GPU. It checks GPU visibility and a two-rank sum before measuring transfers. The baseline divides and all-reduces the whole FP32 buffer. The candidate first unions byte masks for 64-element blocks and packs only blocks with nonzero bits on at least one rank. It reverts to a full reduction when savings are insufficient. The third path uses a single Triton mask scan. `fused_speedup` compares it with the full reduction and `mask_gain` compares it with the original sparse path. Both ratios above one mean a win for the fused path. All exchange candidates must match the reference exactly before timing. Each exchange sample measures the slower rank over five calls, including packing, synchronization and reconstruction. Byte counts measure collective inputs per rank, excluding network framing and replication.

* `exchange` rows include an adaptive policy. If the global mask would save less than 30%, the next 15 calls send the full tensor before probing again. Activity is independent per rank. At 100% activity a separate two-peer experiment packs the sign and fraction with four-bit exponent codes and literal escapes, then gathers padded packets. `dense_bytes` includes the size negotiation. The codec falls back to full reduction when packing cannot save bytes.
* `embedding_sgd` and `linear_sgd` compare stock DDP against the adaptive hook on synthetic batches with 4,194,304 FP32 parameters per model. Each run warms up for four steps and times 24 paired steps from zeroing gradients through the SGD update. The benchmark checks each loss, final gradients and final weights exactly. Input generation and validation are outside timing.
* `adaptive_speedup` uses medians. `adaptive_total_speedup` divides summed stock time by summed adaptive time so periodic probes count. Use the latter to evaluate sustained performance. `bypassed` counts calls that skipped mask construction between probes. Exchange byte fields are per call. Training byte totals cover all timed steps.

### Local validation without scheduling GPUs

```bash
.venv/bin/python validate.py
.venv/bin/python check_exchange.py
```

These use Triton's CPU interpreter and two local Gloo ranks to check math and collective order. They do not validate CUDA hardware or NCCL.
