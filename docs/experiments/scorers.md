# Train and use the discovery scorers

[README home](../../README.md) › [Documentation index](../../README.md#docs-index) › [Experiment protocols](protocols.md) › Discovery scorers

MolPeel ships fitted weights for all four scorers. You can decode a trace immediately. Use [train/](../../train/) when you want to change how the decoder ranks candidates, for example when packet starts are harder to locate on a different channel.

| Scorer | Decision it helps the decoder make | What supplies the label |
| --- | --- | --- |
| [Signal start](#signal-start-scorer) | Where did the new signal begin? | Distance from each proposed start to the simulated start |
| [Symbol interval](#symbol-interval-ranker) | Which symbol spacing should the decoder try first? | The simulated transmitter's symbol interval |
| [Extension prefilter](#extension-prefilter) | Which extensions of the known senders' bit sequences should survive pruning? | Incorrect extension bits compared with the transmitted bits |
| [Candidate vote](#candidate-vote-scorer) | Which proposed footprint should the decoder keep? | The payload accuracy achieved when decoding continues with each proposal |

Start with the [two-seed signal-start example](#signal-start-scorer). Each recipe collects a *bank* of candidates from simulated packets, then fits a scorer from those files. Candidates proposed at the same discovery form one *event*. You can refit the same bank when changing a model or its parameters. For an independent check, reserve separate simulation seeds and keep every candidate from the same event together.

Run the commands from the repository root after [installing MolPeel](../../README.md#readme-quick-start). Set these paths once in the same Bash or Zsh session. E23 uses this layout to find the banks and report feature contributions. E24 takes a bank or model path and compares candidate selections with a baseline.

```bash
bank=results/scorer-banks
ext="$bank/train/training_runs/extend_prefilter_training"
onset="$bank/train/training_runs/onset_start"
interval="$bank/benchmarks/diagnostics/interval_ranker_training"
vote="$bank/train/candidate_vote/bank"
```

## Signal-start scorer

When the decoder suspects a third sender, it sees a residual trace and several possible starting samples. The simulator also knows the actual start. The collector saves the residual window and that reference start. The trainer turns the window into one row per candidate and fits a ridge score that favors starts close to the reference.

```bash
python train/onset_start/collect_onset_bank.py --seeds 61001,61002 --target-tx 3 --out-dir "$onset/bank"
python train/onset_start/train_onset_score.py --index "$onset/bank/onset_bank_index.csv" \
  --rows-out "$onset/onset_training_rows.csv" --out "$onset/onset_score_config.json"
python benchmarks/E_24_discovery_scorers.py onset --input "$onset" --out results/e24-onset
python benchmarks/E_23_feature_contributions.py --learner onset --input "$bank" --out results/e23-onset
```

| After this step | Open | What to look for |
| --- | --- | --- |
| Collect | `$onset/bank/onset_bank_index.csv` | A row with status `captured` points to a saved residual window. A seed can finish without reaching the requested discovery. |
| Fit | `$onset/onset_training_rows.csv` and `$onset/onset_score_config.json` | The CSV lists each proposed start and its error. The JSON holds the feature names, weights, intercept, feature means and standard deviations. Its `metrics.median_abs_error` is measured in samples. |
| Compare selections | `results/e24-onset/events.csv` and `scorers.csv` in the same directory | E24 picks one start by onset contrast and one by fitted score. For each method it divides the absolute start error by the event's symbol interval and reports the median. Lower is better. These results use the fitting bank. |
| Inspect features | `results/e23-onset/features.csv` | See how much each input feature contributes to the fitted scorer on this bank. |

`--seeds 61001,61002` gives two explicit simulator seeds. `--target-tx 3` captures the discovery of the third sender. Use `--target-tx 3 4` to collect both the third and fourth discoveries. For a larger run, replace `--seeds` with `--seed-start 42 --num-seeds 50`. Here `42` initializes the sampling of simulator seeds. The index records which seeds were used. To change the ridge penalty, rerun only the trainer with `--alpha` (default `1.0`). Write the new fit to a different `--out` path to keep both versions.

## Extension prefilter

The collector stops when the receiver has three known senders and is about to trim candidate bit extensions. For each candidate it records the heuristic rank, features and bit errors against the simulated payload. The experiment trains a pairwise logistic model and leaves out one whole event at a time. E24 uses the rank of the best available target, defined by the minimum number of incorrect extension bits.

```bash
python train/extend_prefilter_training/collect_extend_prefilter_training.py \
  --seed-start 3101 --seed-count 2 --workers 1 \
  --rows-out "$ext/extend_prefilter_training_rows.csv" --summary-out "$ext/collection.json"
python train/extend_prefilter_training/train_extend_prefilter_model_zoo.py \
  --methods pairwise_logistic --rows "$ext/extend_prefilter_training_rows.csv" \
  --out "$ext/extend_prefilter_model_zoo.json"
python benchmarks/E_24_discovery_scorers.py extension \
  --input "$ext/extend_prefilter_model_zoo.json" --out results/e24-extension
python benchmarks/E_23_feature_contributions.py --learner extension --input "$bank" --out results/e23-extension
```

For the original collection plan use `--seed-start 3101 --seed-count 10` in a fresh directory. The collector uses consecutive seeds, four 20-bit packets and a minimum of 512 extension combinations. `--workers` is the number of seeds collected in parallel. Check the number of captured events in the collection summary. At least two events with usable candidates are needed for leave-one-event-out fitting. New runs can produce different candidates with the released decoder.

## Symbol-interval ranker

The collector records candidate intervals at each discovery trigger. Fitting groups candidates by event, so proposals from a held-out event stay together. The ridge model supplies the E23 feature calculation. The pairwise logistic model supplies the learned interval-ranking comparison in E24.

```bash
python train/interval_ranker_training/collect_interval_ranker_training.py \
  --seeds 3101,3102 --target-tx 3 --workers 1 --inner-workers 1 --out-dir "$interval"
python train/interval_ranker_training/train_interval_ranker.py \
  --input-rows "$interval/interval_ranker_candidate_rows.csv" --feature-set compact \
  --group-level trigger --methods ridge pairwise_logistic --out-dir "$interval"
python benchmarks/E_24_discovery_scorers.py interval --input "$interval/interval_ranker_config_trigger_compact.json" --out results/e24-interval
python benchmarks/E_23_feature_contributions.py --learner interval --input "$bank" --out results/e23-interval
```

Use `--target-tx 3 4` for both discoveries. Keep `--workers 1 --inner-workers 1` for a local trial. On a server, `--workers` controls how many seeds run at once and `--inner-workers` controls candidate processing within each seed. Budget CPU cores for their product. The fit writes event ranks and Top-1/Top-3 hit rates under `leave_one_event_out`. E24 compares the highest candidate score with the held-out pairwise model. An event whose proposals omit the true interval counts as a miss for both. The archived baseline used an unverified selection rule, so the two baseline values can differ. [Server configuration](../server.md)

## Candidate-vote scorer

Collect the competing footprints, then let the receiver finish decoding with each candidate to obtain outcome labels. Reuse the local bank created by the collector. This replay can be much more expensive than extracting the initial candidates.

```bash
python train/candidate_vote/collect_candidate_vote_bank.py \
  --seeds 3101,3102 --target-tx 4 --out-dir "$vote"
python train/candidate_vote/train_vote_ranker.py --rows "$vote/candidate_vote_bank.csv" \
  --replay-missing-labels --replay-target-tx 4 --require-complete-labels --out "$vote/fit.json"
python benchmarks/E_24_discovery_scorers.py vote --input "$vote/candidate_vote_bank.csv" --out results/e24-vote
python benchmarks/E_23_feature_contributions.py --learner vote --input "$bank" --out results/e23-vote
```

The replay step writes outcome labels back to the bank CSV. Check `replay_status`, `outcome_score` and `tx_recv_accuracy` before reusing it. E23 needs an event with at least two distinct labeled outcomes. Collect additional seeds if all candidates tie. E24 reads the CSV and applies the baseline and the receiver's configured vote weights to the same event. Its payload bit error rates come from the successful replays of the two selected candidates. Ties use capture order, and the labeler floors accuracy at 50%. The archived selection policies are unverified, so the reported baseline and learned values can differ from a fresh comparison.

## Try fitted weights in the decoder

Training writes model files under the output paths you supply. A normal decode reads its coefficients from [molpeel/config.py](../../molpeel/config.py). To try the signal-start fit in one run, save the following as `try_onset.py` in the checkout root. The means and standard deviations matter because the trainer fitted the weights on standardized features.

```python
import json
from pathlib import Path

from molpeel import Settings, cli

if __name__ == "__main__":
    model = Path("results/scorer-banks/train/training_runs/onset_start/onset_score_config.json")
    fit = json.loads(model.read_text(encoding="utf-8"))
    Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURES = tuple(fit["features"])
    Settings.RESIDUAL_SYNC_START_ONSET_SCORE_INTERCEPT = fit["intercept"]
    Settings.RESIDUAL_SYNC_START_ONSET_SCORE_WEIGHTS = fit["weights"]
    Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_MEAN = fit["feature_mean"]
    Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_STD = fit["feature_std"]
    Settings.PROCESSING_MULTI_PROCESSING_NUM = 1
    cli.DEBUG = False
    cli.run()
```

Use three transmitters so the decoder can reach the discovery where it first uses this scorer. To compare against the shipped weights, run the same arguments and seed with the [Quick Use entry point](../quick-use.md).

```bash
python try_onset.py --seed 7 \
  --chan_para1 '[14,56,1.0]' --tran_data1 0101001101011010 \
  --chan_para2 '[17,859,1.0]' --tran_data2 1001001101100101 \
  --chan_para3 '[21,1133,1.0]' --tran_data3 0010110111000110
```

| For another scorer | How its fit maps to the receiver |
| --- | --- |
| Extension | With the shipped feature set, copy `results.pairwise_logistic.weights` from the fitted JSON into `Settings.RESIDUAL_CANDIDATE_PREFILTER_LEARNED_WEIGHTS`. The `learned` prefilter keeps low-cost extensions first. |
| Interval | With `--feature-set compact`, use the JSON's `feature_names` for `RESIDUAL_INTERVAL_RANKER_FEATURES` and the weights and intercept under `full_train.models.ridge.raw_linear` for `RESIDUAL_INTERVAL_RANKER_WEIGHTS` and `RESIDUAL_INTERVAL_RANKER_INTERCEPT`. The deployed `compact_ridge` ranker scores features in their original units. |
| Vote | To fit the receiver's six vote components, pass `--features vote_structural,vote_template,vote_ctpt,vote_adaptive,vote_mse,vote_causal` to the vote trainer. For each component, divide its fitted weight by its saved feature standard deviation and use the result under the unprefixed name in `RESIDUAL_VOTE_MODEL_WEIGHTS`. Centering shifts every candidate's score by the same amount and preserves the ranking. E24 vote reads the configured weights when it ranks the bank. |

For settings shared by subsequent runs and worker processes, use the [configuration guide](../configuration.md). With all four banks collected, `python benchmarks/E_23_feature_contributions.py --input "$bank" --out results/e23-all` writes one feature comparison table.

[Experiment protocols](protocols.md) · [Documentation index](../../README.md#docs-index) · [README home](../../README.md)
