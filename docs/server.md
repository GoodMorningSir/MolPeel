# Configure CPU workers and resume long experiments

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Run the six experiments](experiments/guide.md)

A four-transmitter mixture is one trial. Running eight independent seeds at once starts eight trials. Each trial may also use workers to search candidate channels. Both experiment launchers read the same server JSON. The original benchmark keeps its native outer loop. E1 and E5 parallelize trials, E4 parallelizes intervals for one SNR, and E2, E3 and E6 run the outer loop serially. The tutorial driver distributes independent case/seed pairs. [Experiment options](experiments/guide.md#command-line-parameters)

## Check a run locally

On a laptop, keep one outer worker, one decoder worker and one BLAS thread. Copy the shipped profile to `server-local.json` or use the flag equivalents below. These two commands inspect and run exactly one original E2 trial. Use a fresh output directory for the second command.

```bash
cp docs/experiments/server.json server-local.json
python docs/experiments/original.py E2 --case 50-bits --seed 7 --trials 1 --server server-local.json --list
python docs/experiments/original.py E2 --case 50-bits --seed 7 --trials 1 --workers 1 --decoder-workers 1 --blas-threads 1 --out results/e2-local
```

The preview should print `1 case × 1 trial = 1` and a worker budget of `1 × 1 × 1`. Open `results/e2-local/bit_length_analysis.csv` and check that the 50-bit row has `Total_Tests=1`. For a repeatable check on another machine, use the same seed, case and checkout. A missed transmitter is a possible decoding outcome. A traceback or a missing output file needs investigation.

The shipped local profile contains these settings.

```json
{
  "trial_workers": 1,
  "decoder_workers": 1,
  "blas_threads": 1
}
```

Low concurrency reduces CPU and memory pressure. It still leaves every trial of a full sweep to compute. Original E2 schedules 9,000 trials, E4 schedules 112,500 and E5 schedules 109,200. Use one or two representative cases locally to verify installation, simulation, scoring and output. For a full sweep, measure the slower cases on the target server first and use completed trials per hour to estimate the required allocation. A one-seed run cannot establish behavior or runtime across the entire grid.

## Set a resource budget

The shipped [server.json](experiments/server.json) starts with one trial worker, one decoder worker and one numerical-library thread. To try a job allocated 16 CPUs, save this as a separate file, e.g. `server-16.json` in your working directory.

```json
{
  "trial_workers": 4,
  "decoder_workers": 1,
  "blas_threads": 1
}
```

| Field or override | Type | Meaning |
| --- | --- | --- |
| `trial_workers` / `--workers` | Positive integer, or `"auto"` in JSON | How many independent case/seed pairs may execute simultaneously. The driver starts at most as many workers as pending jobs. |
| `decoder_workers` / `--decoder-workers` | Positive integer | Upper bound for candidate-search processes inside one trial. A value of 1 keeps candidate scoring in the trial process. Small candidate sets can run serially even with a larger budget. |
| `blas_threads` / `--blas-threads` | Positive integer | Thread limit passed to OpenMP and common numerical libraries before loading NumPy. |

Command-line settings override the selected JSON file. The runner prints the resolved budget. On Linux it considers the process CPU affinity, and under Slurm it also reads `SLURM_CPUS_PER_TASK` when set. With `trial_workers: "auto"` it divides this CPU budget by decoder workers × numerical threads. For containers with an additional CPU quota, set an explicit worker count to match the allocation. Memory headroom also affects the useful worker count.

## Calibrate on your machine

1. Pick a representative **single** condition. Measure peak memory and elapsed time for a trial using your scheduler's job accounting, or `/usr/bin/time -v` on Linux with one worker at each level.
2. Start with most parallelism across independent trials. For a 16-CPU allocation, compare four and eight outer workers with the inner and BLAS limits both set to one. Compare completed trials per hour and peak memory. When one trial's memory times the worker count approaches the allocation, reduce outer workers.
3. For just one expensive four-transmitter seed, also try fewer outer workers and more decoder workers. Keep the CPU budget shared across all simultaneous jobs. Trial times vary with the discovered channels and size of the search.

Print a proposed launch without running an experiment:

```bash
python docs/experiments/run.py E1 --server server-16.json --list
```

## Run the original configuration on a server

Preview an original sweep using the server profile above. The small example runs two E4 intervals at one SNR with two repetitions each (four trials). The full example launches all 112,500 trials. For a long allocation, select a group of cases per job and give each job a new output directory.

```bash
python docs/experiments/original.py E4 --case 17-at-29dB --case 21-at-29dB --trials 2 --server server-16.json --list
python docs/experiments/original.py E4 --case 17-at-29dB --case 21-at-29dB --seed 7 --trials 2 --server server-16.json --out results/e4-server-small
python docs/experiments/original.py E4 --server server-16.json --out results/e4-server-full
```

Use any of these commands as the Python line in the Slurm example below. Original scripts write their native CSV or diagnostic files and require a fresh output directory. SQLite checkpointing and the `--resume` examples below apply to the tutorial driver.

## Launch on Linux or Slurm

On a single Linux server, create the log directory before redirecting output.

```bash
mkdir -p results
nohup python -u docs/experiments/run.py E1 --server server-16.json --seed 7 --trials 50 --out results/e1-server > results/e1-server.log 2>&1 &
tail -f results/e1-server.log
```

For Slurm, adapt this job file to the checkout path, partition and allocation at your site. Launch with `sbatch job.sh`. Profiling informs the memory request and time limit. [Slurm job options](https://slurm.schedmd.com/sbatch.html)

```bash
#!/bin/bash
#SBATCH --job-name=molpeel-e1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=molpeel-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python -u docs/experiments/run.py E1 --server server-16.json --seed 7 --trials 50 --out results/e1-server
```

## Inspect or resume

For each finished case/seed, a progress line gives the completion count and status, and the driver commits its record to SQLite. Read the live checkpoint from a separate shell:

```bash
python -c "import sqlite3; db=sqlite3.connect('file:results/e1-server/trials.sqlite?mode=ro',uri=True); print(db.execute('SELECT status,count(*) FROM trials GROUP BY status').fetchall())"
```

After interruption, run the same scientific configuration and output path with `--resume`. A completed trial with a missed transmitter stays completed. A trial interrupted midway restarts from its seed. A recorded software error is retried and its traceback is available in the database.

```bash
python docs/experiments/run.py E1 --server server-16.json --seed 7 --trials 50 --out results/e1-server --resume
```

Each launch appends its time, resource settings, software versions and revision to the history in `run.json`. Changing only the CPU budget is supported. The driver checks the complete selected cases, seed range and source fingerprint before combining results. Changing the scientific setup or source requires a separate output directory. One driver owns each run directory at a time. Place it on storage that supports SQLite file locking. If all trials already finished, resuming regenerates the summary from the checkpoint without running the receiver again. [Result fields and per-trial queries](experiments/guide.md#read-the-results)

---

[Back to the experiment guide](experiments/guide.md) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
