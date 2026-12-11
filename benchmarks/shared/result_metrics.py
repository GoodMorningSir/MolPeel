"""E15, E18–E21, E23 and E24. Recompute reported statistics from matching experiment records supplied by the reader."""

from collections import defaultdict
import csv
import json
import math
from statistics import mean, median

import numpy as np


def accuracy(row, field):
    value = float(row[field])
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"{field} must be a finite percentage")
    return value


def replay_tables(panel, source, learner=None):
    if learner and panel != "6":
        raise ValueError("--learner selects a feature-contribution scorer in panel 6")
    if panel == "6":
        from benchmarks.E_23_feature_contributions import feature_contributions
        groups = feature_contributions(source, learner)
        return {"features.csv": [{key: row[key] for key in ("learner", "display_name", "contribution_percent")}
                                 for group in groups for row in group]}
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if panel == "10":
            return scorer_metrics(reader)
        if panel == "11a":
            return preambles(reader)
        if panel in ("11b", "11c", "11d"):
            return ablation(panel, reader)
        if panel == "12":
            return sensitivity(reader)
        raise ValueError(f"No replay for panel {panel}")


def preambles(rows):
    values = defaultdict(list)
    patterns = ("1101001", "1111111", "1010101")
    sender_count = None
    for row in rows:
        bits = row["Preamble_Bits"]
        if bits not in patterns:
            continue
        count = int(row.get("Transmitter_Count", 4))
        if count not in (3, 4) or (sender_count is not None and count != sender_count):
            raise ValueError("Use one E18 batch with either three or four transmitters.")
        sender_count = count
        for tx in range(1, count + 1):
            field = f"tx{tx}_recv(%)"
            if row[field].strip().lower() not in ("", "nan", "n/a"):
                values[bits, tx].append(100 - accuracy(row, field))
    if sender_count is None:
        raise ValueError("No E18 preamble trials found in the input.")
    result = []
    for bits in patterns:
        for tx in range(1, sender_count + 1):
            if not values[bits, tx]:
                raise ValueError(f"No scores for {bits}, transmitter {tx}")
            result.append(dict(preamble_sequence=bits, transmitter=f"Tx{tx}", BER_pct=mean(values[bits, tx])))
    return {"preambles.csv": result}


def ablation(panel, rows):
    conditions = {
        "11b": ("baseline", "known_interval", "known_start", "known_interval_and_start"),
        "11c": tuple(f"generator_size_{n}" for n in range(3, 11)),
        "11d": tuple(f"extend_bits_{n}" for n in range(1, 6)),
    }[panel]
    values = defaultdict(list)
    for row in rows:
        key = row["condition"]
        if key in conditions:
            for tx in range(1, 4):
                field = f"tx{tx}_recv_accuracy"
                if row[field].strip().lower() not in ("", "nan", "n/a"):
                    values[key].append(100 - accuracy(row, field))
    missing = [c for c in conditions if not values[c]]
    if missing:
        raise ValueError(f"No scored observations for {missing}")
    return {"ablation.csv": [{"condition": key, "ber_pct": mean(values[key])} for key in conditions]}


def scorer_metrics(rows):
    """Compare paired event observations on identical data for each scorer."""
    events = defaultdict(list)
    seen = set()
    learners = ("extension", "onset", "interval", "vote")
    for row in rows:
        name, event = row["learner"], row["event"]
        if name not in learners or not event or (name, event) in seen:
            raise ValueError(f"Invalid or duplicate learner/event: {name}, {event}")
        seen.add((name, event))
        pair = []
        for mode in ("baseline", "learned"):
            if name == "interval" and not row[mode].strip():
                value = math.inf  # The correct interval did not appear in the candidate list.
            else:
                value = float(row[mode])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {mode} observation for {name}, {event}")
            if name in ("extension", "interval") and value != math.inf and (value < 1 or not value.is_integer()):
                raise ValueError("ranks must be positive integers")
            if name == "onset":
                interval = float(row["interval"])
                if not math.isfinite(interval) or interval <= 0:
                    raise ValueError("onset events need a positive symbol interval")
                value = abs(value) / interval
            if name == "vote" and not 0 <= value <= 1:
                raise ValueError("vote BER must be a fraction in [0, 1]")
            pair.append(value)
        events[name].append(pair)
    if not events:
        raise ValueError("No paired scorer events")
    result = []
    def add(name, metric, fn):
        baseline, learned = zip(*events[name])
        result.append(dict(learner=name, metric=metric, events=len(baseline),
                           baseline=fn(baseline), learned=fn(learned)))
    if events["extension"]:
        add("extension", "Mean rank", mean)
        add("extension", "Max rank", max)
    if events["onset"]:
        add("onset", "Normalized median error", median)
    if events["interval"]:
        for k in (1, 3):
            add("interval", f"Top-{k} accuracy (%)", lambda ranks: 100 * mean(r <= k for r in ranks))
    if events["vote"]:
        add("vote", "Post-decoding BER (%)", lambda values: 100 * mean(values))
    return {"scorers.csv": result}


def native_scorer_events(learner, source):
    """Read paired observations directly from the historical experiment programs."""
    if learner == "extension":
        with source.open() as f:
            models = json.load(f)["results"]
        baseline = models["collector_baseline"]["train_all"]["per_event"]
        learned = models["pairwise_logistic"]["leave_one_event_out"]["per_event"]
        if baseline.keys() != learned.keys() or len(baseline) < 2:
            raise ValueError("Extension comparison needs matching events and at least two held-out folds")
        return [dict(learner=learner, event=event, interval="", baseline=baseline[event]["target_rank"],
                     learned=learned[event]["target_rank"]) for event in sorted(baseline)]

    if learner == "interval":
        with source.open() as f:
            fit = json.load(f)
        ranks = fit["leave_one_event_out"]
        baseline = ranks["baseline_top_score"]["per_event"]
        learned = ranks["pairwise_logistic"]["per_event"]
        coverage = fit["candidate_recall"]["per_event"]
        if baseline.keys() != learned.keys() or baseline.keys() != coverage.keys():
            raise ValueError("Interval ranker and baseline must cover the same candidate events")
        return [dict(learner=learner, event=event, interval="",
                     baseline=str(baseline[event]["rank"]) if info["candidate_has_true"] else "",
                     learned=str(learned[event]["rank"]) if info["candidate_has_true"] else "")
                for event, info in coverage.items()]
    if learner == "vote":
        return vote_events(source)
    with (source / "onset_score_config.json").open() as f:
        model = json.load(f)
    features = model["features"]

    def score(row):
        return sum(model["weights"][name] * (float(row[name]) - model["feature_mean"][name])
                   / model["feature_std"][name] for name in features)

    with (source / "bank/onset_bank_index.csv").open(newline="") as f:
        captured = (row for row in csv.DictReader(f) if row["status"] == "captured")
        intervals = {f"{row['seed']}:{row.get('target_tx', '4')}:{i}": row["interval_scale"]
                     for i, row in enumerate(captured)}
    groups = defaultdict(list)
    with (source / "onset_training_rows.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["event_id"]].append(row)
    if groups.keys() != intervals.keys():
        raise ValueError("Onset event IDs differ between the candidate rows and capture index")
    return [dict(learner=learner, event=event, interval=intervals[event],
                 baseline=max(rows, key=lambda r: float(r["log_onset_contrast"]))["start_error"],
                 learned=max(rows, key=score)["start_error"]) for event, rows in groups.items()]


def vote_events(source):
    """Rerank identical candidates with the receiver's legacy and deployed vote keys."""
    from molpeel import DynamicDecoder
    with source.open(newline="") as f:
        groups = defaultdict(list)
        for row in csv.DictReader(f):
            groups[row["event_id"]].append(row)
    events = []
    for event, rows in groups.items():
        if len({int(r["candidate_rank_current"]) for r in rows}) != len(rows):
            raise ValueError(f"Duplicate vote candidate in {event}")
        # Capture order is the deterministic tie-break used when keys are equal.
        rows.sort(key=lambda r: int(r["candidate_rank_current"]))
        paired = dict(learner="vote", event=event, interval="")
        for column, mode in (("baseline", "legacy"), ("learned", "vote")):
            selected = min(rows, key=lambda r: DynamicDecoder._candidate_quality_key_static(
                json.loads(r["quality_json"]), int(r["target_tx"]) - 1, float(r["mse"]), scorer_mode=mode))
            if selected.get("replay_status") != "ok":
                raise ValueError(f"Missing successful downstream replay for {event}, {mode}; finish labeling the bank")
            paired[column] = 1 - accuracy(selected, "tx_recv_accuracy") / 100
        events.append(paired)
    return events


def sensitivity(rows):
    samples = defaultdict(list)
    observed = set()
    params = {"interval", "start", "amplitude", "D", "x"}
    for row in rows:
        param, sigma = row["parameter"], float(row["sigma"])
        if (param, sigma) == ("baseline", 0.0):
            continue
        if param not in params or sigma not in (0.1, 0.2, 0.3, 0.4, 0.5):
            raise ValueError(f"Unknown perturbation {param} at {sigma}")
        trial = (param, sigma, int(row["seed"]))
        if trial in observed:
            raise ValueError(f"Duplicate trial {trial}")
        observed.add(trial)
        for tx in range(1, 4):
            field = f"tx{tx}_encoded_bit_accuracy_pct"
            if row[field].strip().lower() not in ("", "nan", "n/a"):
                # The paper plot reads a CSV written with %.8g. Its precision can
                # change whether a sample on the 1.5-IQR fence is a whisker.
                plotted_accuracy = float(format(accuracy(row, field), ".8g"))
                samples[param, sigma, tx].append(100 - plotted_accuracy)
    if not samples:
        raise ValueError("No perturbation trials in the input")
    from matplotlib.cbook import boxplot_stats
    means, boxes = [], []
    for (param, sigma, tx), values in sorted(samples.items()):
        means.append(dict(parameter=param, sigma=sigma, tx=tx, ber_pct=float(np.mean(values))))
        if sigma == 0.1:
            stats = boxplot_stats(values)[0]
            boxes.append(dict(parameter=param, tx=tx, **{k: stats[k] for k in ("whislo", "q1", "med", "q3", "whishi")}))
    tables = {"means.csv": means}
    if boxes:
        tables["boxes.csv"] = boxes
    return tables
