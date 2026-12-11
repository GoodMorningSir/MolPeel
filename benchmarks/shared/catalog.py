"""Run a MolPeel experiment by ID. Run without arguments to see the catalog."""

import argparse
from pathlib import Path
import subprocess
import sys

CHECKOUT = Path(__file__).resolve().parents[2]
if str(CHECKOUT) not in sys.path:
    sys.path.insert(0, str(CHECKOUT))

# Each entry selects the established implementation and its native protocol.
# Several readouts can use one completed batch.
EXPERIMENTS = {
    "E1": ("A wrong bit and its residual", "waveforms", "4a"),
    "E2": ("A new sender or a poor channel fit", "waveforms", "4b"),
    "E3": ("Pulse overlap in a shared preamble", "waveforms", "5"),
    "E4": ("Footprint estimation with known timing", "benchmark", "E4"),
    "E5": ("Per-sender coded and payload error", "run", "8"),
    "E6": ("Discovery success and runtime", "benchmark", "E6"),
    "E7": ("Average payload error under overlap", "run", "9a"),
    "E8": ("Missed transmitters", "run", "9c"),
    "E9": ("Payload error after successful access", "run", "9d"),
    "E10": ("Short packets", "run", "9b"),
    "E11": ("Long packets", "benchmark", "E11"),
    "E12": ("Noise and symbol spacing", "benchmark", "E12"),
    "E13": ("Second-sender timing and gain", "benchmark", "E13"),
    "E14": ("Absolute parameter errors on one link", "original", "absolute"),
    "E15": ("Relative parameter errors on three links", "original", "12"),
    "E16": ("Pulse shape and discovery", "original", "shape"),
    "E17": ("Shared preambles with one or two senders", "benchmark", "E17"),
    "E18": ("Shared preambles with three or four senders", "original", "11a"),
    "E19": ("Known symbol interval and packet start", "original", "11b"),
    "E20": ("Convolutional generator size", "original", "11cd"),
    "E21": ("Bit-extension length", "original", "11cd"),
    "E22": ("Peak spacing and frequency-based timing", "original", "estimator"),
    "E23": ("Which features determine candidate rank", "replay", "6"),
    "E24": ("Learned and heuristic discovery decisions", "replay", "10"),
}

# Optional operations on an ID reuse a completed run or select a documented variant.
OPERATIONS = {
    "E5": {"reuse": ("rescore", "8")},
    "E7": {"reuse": ("rescore", "9a")},
    "E8": {"reuse": ("rescore", "9c")},
    "E9": {"reuse": ("rescore", "9d")},
    "E15": {"replay": ("replay", "12")},
    "E18": {"three": ("original", "three"), "four": ("original", "11a"), "replay": ("replay", "11a")},
    "E19": {"replay": ("replay", "11b")},
    "E20": {"replay": ("replay", "11c")},
    "E21": {"replay": ("replay", "11d")},
    "E24": {key: ("scorer-events", key) for key in ("extension", "onset", "interval", "vote")},
}


def main(argv=None, *, program="python -m benchmarks"):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog=program, description=__doc__, usage="%(prog)s ID [operation] [options]")
    if not args or args[0] in {"--list", "--help", "-h"}:
        parser.print_help()
        for key, (title, _, _) in EXPERIMENTS.items():
            print(f"{key:4} {title}")
        return 0

    key = args.pop(0).upper()
    if key not in EXPERIMENTS:
        parser.error(f"Unknown experiment {key!r}. Use --list to see the catalog.")
    _, action, target = EXPERIMENTS[key]
    operations = dict(OPERATIONS.get(key, {}))
    if action == "benchmark":
        operations["tutorial"] = ("tutorial", target)
    public_command = f"{program} {key}" if program == "python -m benchmarks" else program
    if args and not args[0].startswith("-"):
        operation = args.pop(0)
        if operation not in operations:
            parser.error(f"{key} has no operation {operation!r}. Available: {', '.join(operations) or 'default only'}.")
        action, target = operations[operation]
        public_command += f" {operation}"

    if action in ("benchmark", "tutorial"):
        if not any(a == "--out" or a.startswith("--out=") for a in args):
            args.extend(["--out", str(Path("results") / key.lower() / action)])
        if action == "benchmark":
            from benchmarks.shared.sweep_runner import main as run_benchmark
            return run_benchmark(args, native_id=target, public_id=key, program=public_command)
        return subprocess.run([sys.executable, str(Path(__file__).with_name("checkpoint_runner.py")), target, *args]).returncode

    from benchmarks.shared.protocol_runner import main as run_protocol
    if action == "run" and not any(a == "--out" or a.startswith("--out=") for a in args):
        args.extend(["--out", str(Path("results") / key.lower())])
    return run_protocol([action, target, *args], public_command=public_command)


def run_numbered(identifier):
    """Run an experiment file using the same arguments as the catalog."""
    raise SystemExit(main([identifier, *sys.argv[1:]], program=Path(sys.argv[0]).name))
