"""Run E4, E6, E11–E13 and E17 with their configured grids and scoring."""

import argparse
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import random
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.shared.checkpoint_runner import HERE, ROOT, positive, resources

MODULES = {
    "E6": "E_06_discovery_and_runtime",
    "E11": "E_11_long_packets",
    "E17": "E_17_shared_preambles",
    "E12": "E_12_noise_and_symbol_spacing",
    "E13": "E_13_second_sender_timing_and_gain",
    "E4": "E_04_footprint_estimation",
}


def conditions(experiment, module):
    """Name the conditions using the values actually consumed by each benchmark."""
    if experiment == "E6":
        cases = {"one": 1, "two": 2, "three": 3, "four": 4}
        defaults = [name for name, count in cases.items() if count in module.transmitter_counts]
        return cases, defaults, module.times_per_transmitter
    if experiment == "E11":
        cases = {f"{n}-bits": n for n in module.bit_lengths}
        repetitions = module.times_per_length
    elif experiment == "E17":
        cases = {f"{bits}-{n}tx": (bits, n) for bits, n in
                 product(module.PREAMBLE_CANDIDATES, module.TRANSMITTER_COUNTS)}
        repetitions = module.TIMES_PER_CASE
    elif experiment == "E12":
        cases = {f"{interval}-at-{snr}dB": (snr, interval) for snr, interval in
                 product(module.SNR_VALUES, module.INTERVALS)}
        repetitions = module.REPETITIONS
    elif experiment == "E13":
        cases = {}
        for test, factors in module.build_test_configs():
            values = "-".join(format(factors[key], ".8g") for key in test["params"])
            cases[f"{test['name']}-{values}"] = (test, factors)
        repetitions = module.times_per_test
    else:
        cases = {"four-known": 4}
        repetitions = 1
    return cases, list(cases), repetitions


def main(argv=None, *, native_id=None, public_id=None, program=None):
    prog = program
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    if native_id is None:
        parser.add_argument("experiment", choices=MODULES)
    parser.add_argument("--case", action="append", help="case name from --list; repeat to select several")
    parser.add_argument("--seed", type=int, help="first of consecutive seeds per case; omit for native seeding")
    parser.add_argument("--trials", type=positive, help="repetitions per selected case; omit for the original count")
    parser.add_argument("--out", type=Path, help="new run directory")
    parser.add_argument("--list", action="store_true", help="list the plan without launching or writing results")
    parser.add_argument("--server", type=Path, default=ROOT / "benchmarks" / "config" / "worker_settings.json", help="JSON CPU settings")
    parser.add_argument("--workers", dest="trial_workers", type=positive, help="outer workers for E6, E12 or E13")
    parser.add_argument("--decoder-workers", type=positive, help="candidate workers per decoder")
    parser.add_argument("--blas-threads", type=positive, help="numerical-library threads per worker")
    args = parser.parse_args(argv)
    exp = native_id or args.experiment
    label = public_id or exp
    out = (args.out or Path("results/benchmarks") / exp).resolve()
    try:
        server, cpus = resources(args)
        os.environ["MOLPEEL_DECODER_WORKERS"] = str(server["decoder_workers"])
        os.environ["MOLPEEL_BENCHMARK_OUT"] = str(out)
        sys.path.insert(0, str(ROOT))
        module = import_module("benchmarks." + MODULES[exp])
        cases, defaults, repetitions = conditions(exp, module)
        names = list(dict.fromkeys(args.case or defaults))
        unknown = set(names) - cases.keys()
        if unknown:
            raise ValueError(f"Unknown cases {sorted(unknown)}. Use --list to see names.")
        values = [cases[name] for name in names]
        saved = module.load_seed_list() if exp == "E6" and args.seed is None else []
        repetitions = args.trials or len(saved) or repetitions
        if saved and repetitions > len(saved):
            raise ValueError(f"The {label} seed file has fewer entries than --trials. Supply --seed for a new range.")
        if args.seed is not None and not 0 <= args.seed <= 2**32 - repetitions:
            raise ValueError("all requested seeds must fit in an unsigned 32-bit integer")
        if exp == "E4" and repetitions != 1:
            raise ValueError(f"{label} produces a diagnostic for one seed per output directory")
        outer = server["trial_workers"] if exp in ("E6", "E12", "E13") else 1
        case_word = "case" if len(names) == 1 else "cases"
        trial_word = "trial" if repetitions == 1 else "trials"
        print(f"{label}: {len(names)} {case_word} × {repetitions} {trial_word} = {len(names) * repetitions}. "
              f"CPU budget {cpus}, outer × decoder × BLAS = {outer} × "
              f"{server['decoder_workers']} × {server['blas_threads']}", flush=True)
        if args.list:
            print("\n".join(names))
            if exp == "E6" and not args.case:
                print("Additional selectable counts: one, two, three")
            return
        out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    seeds = None
    if exp == "E6":
        if args.seed is not None:
            seeds = list(range(args.seed, args.seed + repetitions))
        elif saved:
            seeds = saved[:repetitions]
        else:
            seeds = [random.randrange(2**32) for _ in range(repetitions)]
    plan = {"experiment": label, "benchmark": MODULES[exp], "cases": names,
            "repetitions_per_case": repetitions, "seed_override": args.seed,
            "server": dict(server, trial_workers=outer)}
    if seeds is not None:
        plan["seeds"] = seeds
    (out / "run.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Writing benchmark outputs to {out}", flush=True)
    if exp == "E6":
        module.main(seeds=seeds, counts=values, workers=outer)
    elif exp == "E11":
        module.main(lengths=values, repetitions=repetitions, first_seed=args.seed)
    elif exp == "E17":
        module.main(cases=values, repetitions=repetitions, first_seed=args.seed)
    elif exp == "E12":
        module.main(cases=values, repetitions=repetitions, first_seed=args.seed, workers=outer)
    elif exp == "E13":
        module.main(configs=values, repetitions=repetitions, first_seed=args.seed, workers=outer)
    else:
        module.build_diagnostics(seed=module.SEED if args.seed is None else args.seed)


if __name__ == "__main__":
    main()
