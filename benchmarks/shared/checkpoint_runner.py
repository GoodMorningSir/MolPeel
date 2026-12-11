"""Run or resume tutorial cases for E4, E6, E11–E13 and E17."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
IDS = ("E6", "E11", "E17", "E12", "E13", "E4")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, writer):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", newline="") as file:
        temp = Path(file.name)
    try:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def resources(args):
    settings = read_json(args.server)
    keys = {"trial_workers", "decoder_workers", "blas_threads"}
    if set(settings) != keys:
        raise ValueError(f"server profile must contain {sorted(keys)}")
    for key in keys:
        override = getattr(args, key)
        if override is not None:
            settings[key] = override
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    if os.getenv("SLURM_CPUS_PER_TASK"):
        limits.append(int(os.environ["SLURM_CPUS_PER_TASK"]))
    cpus = max(1, min(limits))
    for key in ("decoder_workers", "blas_threads"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["trial_workers"] == "auto":
        settings["trial_workers"] = max(1, cpus // (settings["decoder_workers"] * settings["blas_threads"]))
    if type(settings["trial_workers"]) is not int or settings["trial_workers"] < 1:
        raise ValueError("trial_workers must be a positive integer or auto")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(settings["blas_threads"])
    return settings, cpus


def run_one(case, seed, workers):
    from benchmarks.shared.packet_trials import simulate
    try:
        return case["name"], seed, "done", simulate(case, seed, workers)
    except Exception:
        return case["name"], seed, "error", {"traceback": traceback.format_exc()}


def source_id():
    import molpeel
    package = Path(molpeel.__file__).parent
    digest = hashlib.sha256()
    for path in (Path(__file__), HERE / "packet_trials.py", HERE / "channel_model_trials.py", *sorted(package.rglob("*.py"))):
        name = path.relative_to(package) if path.is_relative_to(package) else path.name
        digest.update(str(name).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def git_revision():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def export_summary(db, path):
    grouped = defaultdict(list)
    for name, status, raw in db.execute("SELECT name, status, result FROM trials ORDER BY name, seed"):
        grouped[name].append((status, json.loads(raw)))
    fields = ["case", "completed_trials", "error_trials", "active_channels", "missed",
              "incomplete", "decoded", "mean_coded_ber_decoded", "mean_payload_ber_decoded",
              "mean_payload_ber_all_active", "mean_base_nrmse", "mean_nrmse", "mean_elapsed_s"]

    def mean(values):
        return sum(values) / len(values) if values else ""

    def write(file):
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, records in grouped.items():
            done = [r for s, r in records if s == "done"]
            channels = [c for r in done for c in r["channels"]]
            packet = [c for c in channels if "state" in c]
            full = [c for c in packet if c["state"] == "decoded"]
            valid_active = [c["active_ber"] for c in packet if c["active_ber"] is not None]
            row = dict(case=name, completed_trials=len(done), error_trials=len(records) - len(done),
                       active_channels=len(channels), mean_elapsed_s=mean([r["elapsed_s"] for r in done]))
            if packet:
                row.update(missed=sum(c["state"] == "missed" for c in packet),
                           incomplete=sum(c["state"] == "incomplete" for c in packet), decoded=len(full),
                           mean_coded_ber_decoded=mean([c["coded_ber"] for c in full]),
                           mean_payload_ber_decoded=mean([c["payload_ber"] for c in full]),
                           mean_payload_ber_all_active=mean(valid_active) if len(valid_active) == len(packet) else "")
            if channels and "nrmse" in channels[0]:
                row.update(mean_base_nrmse=mean([c["base_nrmse"] for c in channels]),
                           mean_nrmse=mean([c["nrmse"] for c in channels]))
            writer.writerow(row)
    atomic_write(path, write)


def execute(args, cases, server, out):
    import molpeel
    plan = {"experiment": args.experiment, "cases": cases, "first_seed": args.seed,
            "repetitions": args.trials, "source_sha256": source_id()}
    out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(out / "driver.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Another driver holds {out}") from exc
        checkpoint = out / "trials.sqlite"
        if args.resume and not checkpoint.is_file():
            raise ValueError("No checkpoint to resume in this output directory")
        if checkpoint.exists() and not args.resume:
            raise ValueError("This run exists. Select a new --out or use --resume")
        with closing(sqlite3.connect(checkpoint)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS run (plan TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS trials (name TEXT, seed INTEGER, status TEXT, result TEXT, PRIMARY KEY(name, seed))")
            prior = db.execute("SELECT plan FROM run").fetchone()
            if prior and json.loads(prior[0]) != plan:
                raise ValueError("Checkpoint differs in cases, seeds or source. Select a new --out")
            if not prior:
                db.execute("INSERT INTO run VALUES (?)", (json.dumps(plan),))
            db.commit()
            manifest = dict(plan, molpeel=molpeel.__version__, git=git_revision(), python=platform.python_version(),
                            packages={p: metadata.version(p) for p in ("numpy", "scipy", "pykalman", "scikit-learn", "scikit-image")},
                            server=server, launched_utc=datetime.now(timezone.utc).isoformat())
            db.execute("CREATE TABLE IF NOT EXISTS launches (details TEXT NOT NULL)")
            launch = {key: manifest[key] for key in ("server", "launched_utc", "python", "packages", "git")}
            db.execute("INSERT INTO launches VALUES (?)", (json.dumps(launch),))
            db.commit()
            manifest["launches"] = [json.loads(row[0]) for row in db.execute("SELECT details FROM launches ORDER BY rowid")]
            atomic_write(out / "run.json", lambda f: json.dump(manifest, f, indent=2))
            finished = set(db.execute("SELECT name, seed FROM trials WHERE status='done'"))
            total = len(cases) * args.trials
            jobs = [(c, n, server["decoder_workers"]) for c in cases
                    for n in range(args.seed, args.seed + args.trials) if (c["name"], n) not in finished]
            completed = len(finished)
            print(f"{completed}/{total} completed earlier. Results in {out}", flush=True)

            def save(record):
                nonlocal completed
                name, seed, status, result = record
                db.execute("INSERT OR REPLACE INTO trials VALUES (?,?,?,?)",
                           (name, seed, status, json.dumps(result, allow_nan=False)))
                db.commit()
                completed += 1
                print(f"[{completed}/{total}] {name} seed={seed} {status}", flush=True)
                if status == "error":
                    print(result["traceback"], file=sys.stderr, flush=True)

            workers = min(len(jobs), server["trial_workers"])
            if workers <= 1:
                for job in jobs:
                    save(run_one(*job))
            else:
                with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = [pool.submit(run_one, *job) for job in jobs]
                    for future in as_completed(futures):
                        save(future.result())
            export_summary(db, out / "summary.csv")
            print(f"Summary written to {out / 'summary.csv'}", flush=True)
            return int(bool(db.execute("SELECT 1 FROM trials WHERE status='error' LIMIT 1").fetchone()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("experiment", choices=IDS)
    parser.add_argument("--protocol", type=Path, default=ROOT / "benchmarks" / "config" / "tutorial_cases.json", help="scientific conditions")
    parser.add_argument("--server", type=Path, default=ROOT / "benchmarks" / "config" / "worker_settings.json", help="CPU settings")
    parser.add_argument("--workers", dest="trial_workers", type=positive, help="concurrent trials")
    parser.add_argument("--decoder-workers", type=positive, help="candidate workers per trial")
    parser.add_argument("--blas-threads", type=positive, help="numerical library threads per worker")
    parser.add_argument("--seed", type=int, default=7, help="first seed, shared across conditions")
    parser.add_argument("--trials", type=positive, default=1, help="consecutive seeds per condition")
    parser.add_argument("--case", action="append", help="select a named case, repeatable")
    parser.add_argument("--out", type=Path, help="run directory (default results/E6, etc.)")
    parser.add_argument("--list", action="store_true", help="print the resolved cases and worker budget and exit")
    parser.add_argument("--resume", action="store_true", help="skip completed case/seed pairs and retry errors")
    args = parser.parse_args()
    try:
        if args.seed < 0 or args.seed + args.trials > 2 ** 32:
            raise ValueError("seeds must be in [0, 2^32)")
        server, cpus = resources(args)
        from benchmarks.shared.packet_trials import resolve_cases
        cases = resolve_cases(read_json(args.protocol), args.experiment)
        if args.case:
            unknown = set(args.case) - {c["name"] for c in cases}
            if unknown:
                raise ValueError(f"Unknown cases: {sorted(unknown)}")
            cases = [c for c in cases if c["name"] in args.case]
        print(f"CPU budget {cpus}, trials × decoder workers × BLAS threads: "
              f"{server['trial_workers']} × {server['decoder_workers']} × {server['blas_threads']}", flush=True)
        if server["trial_workers"] * server["decoder_workers"] * server["blas_threads"] > cpus:
            print("Requested concurrency exceeds this CPU budget.", file=sys.stderr)
        if args.list:
            print(json.dumps(cases, indent=2))
            return 0
        return execute(args, cases, server, args.out or Path("results") / args.experiment)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
