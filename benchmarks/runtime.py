"""Process settings shared by the original benchmark scripts and their CLI workers."""

import os
from pathlib import Path
import random

import numpy as np

from molpeel import Settings, cli

if "MOLPEEL_DECODER_WORKERS" in os.environ:
    Settings.PROCESSING_MULTI_PROCESSING_NUM = int(os.environ["MOLPEEL_DECODER_WORKERS"])


def output_dir(fallback):
    """Keep stand-alone script paths unless a launcher supplies a run directory."""
    return Path(os.environ.get("MOLPEEL_BENCHMARK_OUT", fallback))


if __name__ == "__main__":
    # The parent benchmark owns the CSV files. Keep per-trial stdout markers.
    params = cli.get_run_params()
    random.seed(params["seed"])
    np.random.seed(params["seed"])
    cli.run(params, write_accuracy_csv=False)
