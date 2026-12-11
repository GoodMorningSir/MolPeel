"""Coordinate numbered MolPeel experiments and aggregate their results."""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.shared.checkpoint_runner import HERE, ROOT, atomic_write, execute, positive, resources

sys.path.insert(0, str(ROOT))
TX = [(14, 50), (17, 853), (21, 1400), (24, 2051)]
LIVE = ("8", "9a", "9b", "9c", "9d", "11a", "11b", "11c", "11d", "12")
PANELS = ("6", "8", "9a", "9b", "9c", "9d", "10", "11a", "11b", "11c", "11d", "12")


REPORT_COLUMNS = {
    "6": [("fig06_features", "learner display_name contribution_percent")],
    "8": [("fig08_ber", "count tx stage ber_pct sd_pp")],
    "9a": [("fig09a_concurrency", "count MolPeel")],
    "9b": [("fig09b_length", "bits MolPeel")],
    "9c": [("fig09c_access", "count tx failure_pct")],
    "9d": [("fig09d_all_detected", "count MolPeel")],
    "10": [("fig10_scorers", "learner metric baseline learned direction")],
    "11a": [("fig11a_preamble", "preamble_sequence transmitter BER_pct")],
    "11b": [("fig11b_timing", "condition BER_pct")],
    "11c": [("fig11c_generator", "generator_size BER_pct")],
    "11d": [("fig11d_extension", "extend_bits BER_pct")],
    "12": [("fig12_means", "parameter sigma tx ber_pct"),
           ("fig12_boxes", "parameter tx whislo q1 med q3 whishi")],
}


SIMULATION_IDS = {"8": "E5", "9a": "E7", "9c": "E8", "9d": "E9", "9b": "E10",
                  "11a": "E18", "11b": "E19", "11c": "E20", "11d": "E21", "12": "E15"}


def cases_for(panel):
    def case(name, count, payload=20, preamble="1101001", generator=5, extension=3):
        return {"experiment": SIMULATION_IDS[panel], "name": name,
                "transmitters": [dict(interval=i, offset=s, amplitude=1.0) for i, s in TX[:count]],
                "payload_bits": payload, "preamble": preamble, "generator_size": generator,
                "lookahead": extension, "snr_db": None}

    if panel in ("8", "9a", "9c", "9d"):
        return [case(f"{n}tx", n) for n in range(2 if panel == "9a" else 1, 5)]
    if panel == "9b":
        return [case(f"{bits}-bits", 2, payload=bits) for bits in (16, 64, 128, 256)]
    if panel == "11a":
        return [case(bits, 4, preamble=bits) for bits in ("1101001", "1111111", "1010101")]
    if panel == "11b":
        return [case(name, 3) for name in ("baseline", "known_interval", "known_start", "known_interval_and_start")]
    if panel == "12":
        grid = [dict(case("baseline", 3), parameter="baseline", sigma=0.0)]
        for parameter in ("interval", "start", "amplitude", "D", "x"):
            for percent in (10, 20, 30, 40, 50):
                grid.append(dict(case(f"{parameter}_pct_{percent}", 3), parameter=parameter, sigma=percent / 100))
        return grid
    if panel == "11c":
        return [case(f"G{g}", 3, generator=g) for g in range(3, 11)]
    if panel == "11d":
        return [case(f"extend-{n}", 3, extension=n) for n in range(1, 6)]
    raise ValueError(f"No fresh simulation configured for panel {panel}")


def write_records(path, rows):
    def write(f):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def summarize_simulations(panel, cases, out, *, checkpoint_dir=None):
    """Reduce only completed trials. Retain missing/incomplete measurements explicitly."""
    grouped = defaultdict(list)
    checkpoint = ((checkpoint_dir or out) / "trials.sqlite").resolve().as_uri() + "?mode=ro"
    if panel == "12":
        export_sensitivity(cases, out, checkpoint)
        return
    with closing(sqlite3.connect(checkpoint, uri=True)) as db:
        for name, raw in db.execute("SELECT name,result FROM trials WHERE status='done' ORDER BY seed"):
            grouped[name].append(json.loads(raw)["channels"])

    rows = []
    for case in cases:
        name = case["name"]
        trials = grouped[name]
        count = len(case["transmitters"])

        def emit(tx, metric, values):
            measured = [v for v in values if v is not None]
            rows.append({"case": name, "tx": tx, "metric": metric, "completed_trials": len(trials),
                         "eligible_observations": len(values), "scored_observations": len(measured),
                         "mean_pct": 100 * statistics.mean(measured) if measured and len(measured) == len(values) else "",
                         "sd_pp": 100 * statistics.stdev(measured) if len(measured) == len(values) and len(measured) > 1 else ""})

        if panel in ("8", "9c", "11a"):
            for index in range(count):
                link = [trial[index] for trial in trials]
                if panel == "9c":
                    emit(index + 1, "access_failure", [float(ch["state"] == "missed") for ch in link])
                else:
                    if panel == "8":
                        emit(index + 1, "pre_ber", [0.5 if ch["state"] == "missed" else ch["coded_ber"] for ch in link])
                    emit(index + 1, "post_ber", [ch["active_ber"] for ch in link])
        elif panel == "9d":
            emit("all", "post_ber_accessed_links",
                 [ch["active_ber"] for trial in trials for ch in trial if ch["state"] != "missed"])
            fully_matched = [trial for trial in trials if all(ch["state"] != "missed" for ch in trial)]
            emit("all", "post_ber_full_access_trials",
                 [ch["active_ber"] for trial in fully_matched for ch in trial])
        else:
            emit("all", "post_ber", [ch["active_ber"] for trial in trials for ch in trial])
    write_records(out / "panel.csv", rows)


def export_sensitivity(cases, out, checkpoint):
    from benchmarks.shared.result_metrics import sensitivity
    specs = {c["name"]: c for c in cases}
    raw = []
    with closing(sqlite3.connect(checkpoint, uri=True)) as db:
        for name, seed, result in db.execute("SELECT name,seed,result FROM trials WHERE status='done' ORDER BY name,seed"):
            spec = specs[name]
            trial = json.loads(result)
            row = dict(condition=name, parameter=spec["parameter"], sigma=spec["sigma"], seed=seed)
            for ch, parameters in zip(trial["channels"], trial["receiver_parameters"]):
                prefix = f"tx{ch['tx']}_"
                row[prefix + "encoded_bit_accuracy_pct"] = str(ch["frame_accuracy_pct"])
                row[prefix + "state"] = ch["state"]
                for key, value in parameters.items():
                    row[prefix + key] = value
            raw.append(row)
    if not raw:
        return
    write_records(out / "raw_results.csv", raw)
    # A baseline-only smoke run still produces the per-link panel and raw records.
    panel_rows = []
    for name in specs:
        batch = [r for r in raw if r["condition"] == name]
        for tx in range(1, 4):
            field = f"tx{tx}_encoded_bit_accuracy_pct"
            values = [100 - float(r[field]) for r in batch if r[field] != ""]
            panel_rows.append(dict(case=name, tx=tx, metric="pre_ber", completed_trials=len(batch),
                                   scored_observations=len(values), mean_pct=statistics.mean(values) if values else ""))
    write_records(out / "panel.csv", panel_rows)
    if any(r["case"] != "baseline" and r["scored_observations"] for r in panel_rows):
        for file, rows in sensitivity(raw).items():
            write_records(out / file, rows)


def reuse_concurrency_batch(panel, source, out):
    with closing(sqlite3.connect((source / "trials.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        plan = json.loads(db.execute("SELECT plan FROM run").fetchone()[0])
        if plan["experiment"] not in ("E5", "E7", "E8", "E9", "Fig8", "Fig9a", "Fig9c", "Fig9d"):
            raise ValueError("Use a concurrency checkpoint from E5, E7, E8 or E9")
        available = {c["name"]: c for c in plan["cases"]}
        counts = dict(db.execute("SELECT name,count(*) FROM trials WHERE status='done' GROUP BY name"))
    selected = []
    for case in cases_for(panel):
        saved = available.get(case["name"])
        if saved is None:
            continue
        if dict(saved, experiment=case["experiment"]) != case:
            raise ValueError(f"Incompatible scientific settings in {case['name']}")
        if counts.get(case["name"], 0) != plan["repetitions"]:
            raise ValueError(f"Resume the source batch to finish {case['name']} before reusing it")
        selected.append(case)
    if not selected:
        raise ValueError("No matching transmitter counts in the source batch")
    out.mkdir(parents=True, exist_ok=False)
    summarize_simulations(panel, selected, out, checkpoint_dir=source)
    print(f"Scored {', '.join(c['name'] for c in selected)} from {source} into {out / 'panel.csv'}")


def main(argv=None, *, public_command=None):
    def select(subparser, name, choices):
        if public_command and subparser is commands.choices.get(argv[0]):
            subparser.prog = public_command
            subparser.set_defaults(**{name: argv[1]})
        else:
            subparser.add_argument(name, choices=choices)

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    original = commands.add_parser("original", help="run a protocol with the current MolPeel decoder")
    select(original, "panel", ("11a", "11b", "11cd", "12", "shape", "estimator", "three", "absolute"))
    original.add_argument("--trials", type=positive, default=1, help="seeds per condition, up to the protocol's seed count")
    original.add_argument("--workers", type=positive, default=1, help="parallel trial processes (default 1)")
    original.add_argument("--out", type=Path, required=True, help="destination for this batch")
    original.add_argument("--smoke", action="store_true", help="parameter sensitivity only: three conditions on the first seed")
    waves = commands.add_parser("waveforms", help="generate the example residuals and preambles")
    select(waves, "panel", ("4a", "4b", "5"))
    waves.add_argument("--out", type=Path, required=True, help="new output directory")
    scores = commands.add_parser("scorer-events", help="read the original scorer experiment output")
    select(scores, "learner", ("extension", "onset", "interval", "vote"))
    scores.add_argument("--input", type=Path, required=True,
                        help="native model JSON for extension/interval, bank directory for onset, or labeled vote CSV")
    scores.add_argument("--out", type=Path, required=True, help="new output directory")
    ref = commands.add_parser("reported", help="read the MolPeel series from existing summary tables")
    select(ref, "panel", PANELS)
    ref.add_argument("--input", type=Path, required=True, help="directory containing the archived aggregate CSVs")
    replay = commands.add_parser("replay", help="aggregate an existing experiment batch")
    select(replay, "panel", ("6", "10", "11a", "11b", "11c", "11d", "12"))
    replay.add_argument("--input", required=True, type=Path, help="input CSV, or a labeled candidate bank for feature contributions")
    replay.add_argument("--out", required=True, type=Path, help="new output directory")
    replay.add_argument("--learner", choices=("extension", "onset", "interval", "vote"),
                        help="evaluate one scorer (default: all four)")
    reuse = commands.add_parser("rescore", help="reuse completed concurrency trials for another panel")
    select(reuse, "panel", ("8", "9a", "9c", "9d"))
    reuse.add_argument("--input", type=Path, required=True, help="completed concurrency run directory")
    reuse.add_argument("--out", type=Path, required=True, help="new summary directory")
    run = commands.add_parser("run", help="run or resume fresh simulations on the released channel model")
    select(run, "panel", LIVE)
    run.add_argument("--case", action="append", help="select one condition; repeat for more")
    run.add_argument("--seed", type=int, default=7, help="first seed shared by the selected cases")
    run.add_argument("--trials", type=positive, default=1, help="consecutive seeds per case (default 1)")
    run.add_argument("--server", type=Path, default=ROOT / "benchmarks" / "config" / "worker_settings.json")
    run.add_argument("--workers", dest="trial_workers", type=positive)
    run.add_argument("--decoder-workers", type=positive)
    run.add_argument("--blas-threads", type=positive)
    run.add_argument("--list", action="store_true", help="show conditions and workload without running")
    run.add_argument("--resume", action="store_true", help="retry missing or errored trials in the same directory")
    run.add_argument("--out", type=Path, help="directory for checkpoint and results")
    args = parser.parse_args([argv[0], *argv[2:]] if public_command else argv)
    try:
        if args.action == "original":
            limit = 50 if args.panel == "absolute" else 200
            if args.trials > limit:
                raise ValueError(f"This protocol covers up to {limit} seeds per condition")
            if args.smoke and args.panel not in ("12", "absolute"):
                raise ValueError("--smoke selects the three-condition parameter sensitivity check")
            out = str(args.out.resolve())
            if args.panel in ("11a", "three"):
                count = "4" if args.panel == "11a" else "3"
                cmd = ["-m", "benchmarks.shared.preamble_concurrency_batch", "--transmitters", count,
                       "--times-per-case", str(args.trials), "--output-dir", out]
            elif args.panel in ("12", "absolute"):
                runner = "benchmarks.shared.relative_sensitivity_batch" if args.panel == "12" else "benchmarks.shared.absolute_sensitivity_batch"
                cmd = ["-m", runner, "--output-dir", out]
                cmd += ["--smoke"] if args.smoke else ["--seed-count", str(args.trials)]
            else:
                experiment = {"11b": "E19", "11cd": "E20", "shape": "E16", "estimator": "E22"}[args.panel]
                cmd = ["-m", "benchmarks.shared.design_ablations", "--experiment", experiment,
                       "--seed-count", str(args.trials), "--output-root", out]
            return subprocess.run([sys.executable, *cmd, "--workers", str(args.workers)],
                                  cwd=ROOT).returncode
        if args.action == "waveforms":
            from benchmarks.shared.waveform_examples import panel_waveforms
            frame = panel_waveforms(args.panel)
            args.out.mkdir(parents=True, exist_ok=False)
            frame.to_csv(args.out / "waveforms.csv", index=False, float_format="%.9f")
            print(f"Wrote {len(frame)} samples to {args.out / 'waveforms.csv'}")
            return 0
        if args.action == "scorer-events":
            from benchmarks.shared.result_metrics import native_scorer_events, scorer_metrics
            events = native_scorer_events(args.learner, args.input)
            summary = scorer_metrics(events)["scorers.csv"]
            args.out.mkdir(parents=True, exist_ok=False)
            write_records(args.out / "events.csv", events)
            write_records(args.out / "scorers.csv", summary)
            print(f"Scored {len(events)} paired {args.learner} events in {args.out}")
            return 0
        if args.action == "rescore":
            reuse_concurrency_batch(args.panel, args.input, args.out)
            return 0
        if args.action == "reported":
            writer = csv.writer(sys.stdout, lineterminator="\n")
            for name, fields in REPORT_COLUMNS[args.panel]:
                columns = fields.split()
                with (args.input / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                    print(name)
                    writer.writerow(columns)
                    for row in csv.DictReader(f):
                        if row.get("parameter") != "baseline":
                            writer.writerow([row[key] for key in columns])
            return 0
        if args.action == "replay":
            from benchmarks.shared.result_metrics import replay_tables
            tables = replay_tables(args.panel, args.input, args.learner)
            args.out.mkdir(parents=True, exist_ok=False)
            for filename, rows in tables.items():
                write_records(args.out / filename, rows)
            print(f"Wrote {', '.join(tables)} to {args.out}")
            return 0

        if not 0 <= args.seed <= 2**32 - args.trials:
            raise ValueError("seed range must fit in an unsigned 32-bit integer")
        if args.panel in ("11a", "11b", "11c", "11d", "12"):
            print("This run uses the current-model variant. Use 'original' for the protocol's configured conditions.", flush=True)
        server, cpus = resources(args)
        cases = cases_for(args.panel)
        if args.case:
            unknown = set(args.case) - {c["name"] for c in cases}
            if unknown:
                raise ValueError(f"Unknown conditions {sorted(unknown)}. Use --list to inspect this panel.")
            cases = [c for c in cases if c["name"] in args.case]
        print(f"{len(cases)} conditions × {args.trials} seeds = {len(cases) * args.trials} trials. "
              f"CPU allocation {cpus}, outer/decoder/BLAS workers "
              f"{server['trial_workers']}/{server['decoder_workers']}/{server['blas_threads']}.", flush=True)
        if args.list:
            print(json.dumps(cases, indent=2))
            return 0
        out = args.out or Path("results") / SIMULATION_IDS[args.panel].lower()
        args.experiment = SIMULATION_IDS[args.panel]
        status = execute(args, cases, server, out)
        summarize_simulations(args.panel, cases, out)
        print(f"Experiment metrics: {out / 'panel.csv'}")
        return status
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
