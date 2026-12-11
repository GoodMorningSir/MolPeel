<p align="center">
  <img src="docs/assets/molpeel-logo.png" width="320" alt="Four colored molecular pulse tails peeling away from one rainbow-shaped signal">
</p>

<h1 align="center">🌈 MolPeel: Many-to-One Molecular Communication Beyond X-Division Multiple Access</h1>

<p align="center"><a href="#readme-quick-start">Quick Start</a> · <a href="#docs-index">Documentation index</a></p>

**Molecular communication** uses molecules to carry a message from a transmitter to a receiver. In the left panel below, three transmitters at different tissue sites report local measurements by releasing molecules into the bloodstream. Blood flow carries the molecules downstream while diffusion spreads each pulse. The colored curves show each sender's contribution over time. The sensor measures their sum, shown in black.

**MolPeel** is a multiple-access framework for many-to-one molecular communication. When several in-body devices transmit at once, their signals overlap in a single concentration trace. Conventional X-division schemes distinguish senders by assigning them different molecule types, time slots, or codes. These assignments require advance coordination or additional signaling capabilities at the transmitter.

**MolPeel** builds on the observation that the shape and decay of a molecular pulse depend on the path it travels. Its algorithm uses these natural channel *footprints* to discover active links and jointly decode overlapping packets. In experiments on mixtures derived from microfluidic channel measurements, MolPeel recovered individual payloads from concurrent transmitters without assigning a separate signaling resource to each sender.

In the **molecular communication via diffusion (MCvD)** example on the right, each sender puts a shared preamble and verification bits ahead of its convolutionally encoded payload. It sends the packet using *on–off keying*, releasing a pulse of molecules for `1` and making no new release for `0`. In panel (a), MolPeel reconstructs Tx1's contribution to the mixture. Subtracting that prediction reveals Tx2's preamble in panel (b). MolPeel then jointly estimates the two coded streams, removes their prefixes, and applies Viterbi decoding to recover the original payloads.

🎉🎉🎉 Congratulations! Our paper [*Many-to-One Molecular Communication: Moving Beyond X-Division Multiple Access*](docs/Many-to-One%20Molecular%20Com..pdf) has been accepted to **IEEE INFOCOM 2027**!

<p align="center">
  <a href="docs/assets/communication-and-decoding.png">
    <img src="docs/assets/communication-and-decoding.png" width="920" alt="Left, three transmitters release molecules into the bloodstream and one sensor records their combined concentration. Right, MolPeel reconstructs Tx1 from a two-sender mixture in panel (a). Subtracting that reconstruction reveals Tx2's preamble in panel (b).">
  </a><br>
  <em>Three senders share one sensor (left). Subtracting Tx1's fit reveals Tx2's preamble (right).</em>
</p>

<a name="readme-quick-start"></a>

## ⚡ Quick Start

This walkthrough takes you from a fresh installation to decoding a known mixture, following a packet through the receiver, and running a one-seed experiment. The examples run on a CPU with Python 3.10 or later. In the repository root, install MolPeel in a virtual environment. The commands below use Bash. [Windows installation](docs/quickstart.md#install)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the built-in simulation from the checkout root.

```bash
python main.py
```

The shipped `main.py` sets `cli.DEBUG = True`. It generates a 20-bit payload for each of four transmitters, mixes their signals at one sensor, and runs the decoder. No input file or transmitter arguments are needed. At the end, compare `TX_COUNT` (senders simulated) with `CHNL_PRED_COUNT` (streams discovered). Four-way decoding can take a few minutes. For a smaller run with payloads you choose, use Quick Use below.

<a name="readme-quick-use"></a>

### 🛠️ Quick Use

To simulate your own transmissions, change the mode in [main.py](main.py) to `False`.

```python
from molpeel import cli

run = cli.run

if __name__ == "__main__":
    cli.DEBUG = False
    run()
```

Start two senders with known payloads. Tx1 sends a coded symbol every 14 samples. Tx2 starts at sample 859, while Tx1 is still transmitting.

```bash
python main.py --seed 7 \
  --chan_para1 '[14,56,1.0]' --tran_data1 0101001101011010 \
  --chan_para2 '[17,859,1.0]' --tran_data2 1001001101100101
```

| Argument | Type and units | How to choose it |
| --- | --- | --- |
| `--chan_paraN` | JSON array `[interval, offset, amplitude]` | Give each sender its own numbered triple. Use positive integer intervals in samples per coded symbol and nonnegative integer offsets on the common sample clock. Start with gain `1.0` for both senders to compare timing at equal amplitude. |
| `--tran_dataN` | String of `0` and `1` | Pair it with the same sender number. Use a short payload with leading zeroes preserved so you can check the decoded bits. Supply only the first pair for a one-sender run. |
| `--seed` | Optional integer, 0–4294967295 | Use `7` to repeat this example. Keep the seed fixed when comparing two settings so they start from the same random state. |
| `--generator` | Optional JSON matrix of binary convolutional taps | Omit it for the default five-row code. Supply a matrix when testing a different code. It is used for all transmitters and the decoder. |

For this example, look for `CHNL_PRED_COUNT_START:2:CHNL_PRED_COUNT_END`. Open `result.csv` in the working directory and compare the sent and recovered payloads in the last row. The [Quick Use tutorial](docs/quick-use.md) explains the timing choices, how to change one parameter, and how to read the accuracy output.

To tune the receiver, edit the defaults in [molpeel/config.py](molpeel/config.py) or set `molpeel.Settings` before `run()`. For example, `GENERATOR_SIZE` selects the default code and `DEFAULT_EXTENDED_BITS_NUM` controls how many information bits the decoder explores ahead. [Configuration tutorial](docs/configuration.md#configure-a-receiver-in-python) · [Settings reference with types, defaults and source lines](docs/settings-reference.md)

<a name="readme-first-signal"></a>

### 🧬 Decode your first molecular signal

Generate two overlapping packets, decode their shared concentration trace, and save the observation and reconstructed waveforms.

```bash
python examples/basic_pipeline.py --transmitters 2 --output results/two.png --save-trace results/two.csv
```

The example uses seed 7 and checks every recovered payload bit. Look for these two lines in the output.

```text
Tx 1  sent 0101001101011010  recovered 0101001101011010
Tx 2  sent 1001001101100101  recovered 1001001101100101
```

Open `results/two.png` to see the second preamble emerge after the receiver subtracts the first stream's predicted signal. [Compare the residual with the two-sender illustration](docs/assets/communication-and-decoding.png)

To decode the saved observation in a fresh process, supply the 16-bit payload length and a search limit of two transmitters.

```bash
python examples/decode_trace.py results/two.csv --payload-bits 16 --max-transmitters 2
```

Working with your own sensor? Follow the [Testbed guide](docs/testbed.md) to prepare a recording or fit a channel from one pulse.

To try greater overlap, choose either the three- or four-transmitter example below. The walkthrough gives the expected payload for each stream. [Three- and four-transmitter examples](docs/quickstart.md#generate-the-observations)

```bash
python examples/basic_pipeline.py --transmitters 3 --save-trace results/three.csv
python examples/basic_pipeline.py --transmitters 4 --save-trace results/four.csv
```

<a name="readme-receiver"></a>

### 🧭 Follow a packet through the receiver

1. **Build the mixture.** Each `ChannelModel_Tx` frames and encodes its payload, then generates a concentration waveform. The example adds all waveforms on the same sample clock. [Build a mixture](docs/build-mixture.md)
2. **Acquire the first channel.** `SignalProcessor` isolates the initial preamble peaks. `StationaryProcessor` uses their spacing to estimate the symbol interval and fit the response to a single release. [Fit the first footprint](docs/footprint.md)
3. **Discover the overlapping packets.** `DynamicDecoder` compares joint bit hypotheses against the observed samples. Follow the three-transmitter example to see which residual reveals the third sender and which earlier decisions the receiver replays. [Follow the third arrival](docs/joint-decoding.md)
4. **Recover the payload.** The decoder returns a framed bit string for each discovered stream. Remove the validation prefix, crop to the expected coded length, and apply Viterbi decoding to recover the original information bits. [Decode a sensor recording](docs/receiver.md)

<p align="center">
  <a href="docs/assets/receiver-architecture.svg">
    <img src="docs/assets/receiver-architecture.svg" width="920" alt="Four implementation steps lead from per-sender waveforms to decoded payloads. Within DynamicDecoder, a persistent residual triggers channel discovery. A confirmed footprint lets the decoder replay overlapping bits.">
  </a><br>
  <em>MolPeel searches for new senders in the residual and uses their confirmed footprints to decode overlapping packets.</em>
</p>

The API guide lists the input and output types at each step. The configuration guides explain which parameters affect framing, estimation, and discovery. [Python types and API](docs/python-api.md) · [Configuration tutorial](docs/configuration.md) · [Full settings reference](docs/settings-reference.md) · [Design and source code](docs/implementation.md)

<a name="readme-experiments"></a>

### 🧪 Run an experiment

Start with **E1**. A sender releases one pulse for a `1`. If the decoder reads that bit incorrectly, part of the pulse remains after subtraction. E1 lets you see that error carry into the next symbol without running a batch of random trials.

```bash
python benchmarks/E_01_wrong_bit_residual.py --out results/e1-first
```

Open `results/e1-first/waveforms.csv`. Plot `correct_residual` and `wrong_residual` against `time_s` on the same axes. For a first **packet decode**, run E5 with one sender and one seed. In `panel.csv`, compare the bit error rate (BER) before and after error correction.

```bash
python benchmarks/E_05_per_sender_ber.py --case 1tx --seed 7 --trials 1 --out results/e5-first
```

Each experiment below links to its inputs, commands and output files. On a laptop, use a single worker to check a case. The full noise and sensitivity sweeps can take a day or longer. [Experiment options](docs/experiments/protocols.md#start-locally) · [Server settings](docs/server.md)

**How overlapping signals look**

- [E1 · A wrong bit](docs/experiments/protocols.md#e1) — Compare the residual after a correct bit decision with the tail left by a wrong one.
- [E2 · A new sender or a poor fit?](docs/experiments/protocols.md#e2) — Subtract two explanations from the same mixture and inspect which one accounts for the remaining pulses.
- [E3 · Preamble spacing](docs/experiments/protocols.md#e3) — Send the same seven bits at three symbol intervals and see where adjacent peaks merge.
- [E4 · Footprint estimation](docs/experiments/guide.md#e4) — Give the estimator the true timing and compare its fitted pulse with a clean single-release probe.

**How many packets come back?**

- [E5 · Recovery by sender](docs/experiments/protocols.md#e5) — Mix one to four senders and measure coded-bit and recovered-payload BER separately for each one.
- [E6 · Discovery and runtime](docs/experiments/guide.md#e6) — Count how often the receiver finds the correct number of senders and how long each decode takes.
- [E7 · Error across all active senders](docs/experiments/protocols.md#e7) — Compare average payload BER as concurrency rises from two to four, including missed senders.
- [E8 · Missed senders](docs/experiments/protocols.md#e8) — Count how often each transmitted packet goes undetected.
- [E9 · Recovery after discovery](docs/experiments/protocols.md#e9) — Compare payload BER for detected senders with BER in trials where every sender was found. E7–E9 can all reuse one E5 batch.

**Packet length, noise and channel variation**

- [E10 · Short packets](docs/experiments/protocols.md#e10) — Compare two senders carrying 16, 64, 128 or 256 information bits each.
- [E11 · Long packets](docs/experiments/guide.md#e11) — Sweep 18 lengths from 50 to 2,000 bits and track discovery success and payload accuracy.
- [E12 · Noise and symbol spacing](docs/experiments/guide.md#e12) — Change noise and symbol interval together. Read packet loss alongside BER among successful decodes.
- [E13 · Second-sender timing and gain](docs/experiments/guide.md#e13) — Hold the first sender fixed and vary the second sender’s interval, offset and amplitude, individually and in pairs.
- [E14 · Absolute parameter errors](docs/experiments/protocols.md#e14) — Add Gaussian errors of two sizes to one of five parameters on the second link.
- [E15 · Relative parameter errors](docs/experiments/protocols.md#e15) — Perturb one parameter by 10–50% on three links and compare their coded-bit errors.
- [E16 · Pulse shape](docs/experiments/protocols.md#e16) — Compare discovery and decoding when each release follows a long-tailed or half-sine response.

**Which design choices matter?**

- [E17 · Shared preambles with one or two senders](docs/experiments/guide.md#e17) — Compare three seven-bit patterns and check whether the receiver discovers both streams.
- [E18 · Shared preambles in a crowded mixture](docs/experiments/protocols.md#e18) — Run three or four senders with the same prefix and compare accuracy by sender.
- [E19 · Known symbol interval and start](docs/experiments/protocols.md#e19) — Supply either timing value, both or neither to measure how much each contributes to decoding.
- [E20 · Convolutional generator size](docs/experiments/protocols.md#e20) — Vary generator size from 3 to 10 with three extension bits. Compare payload BER.
- [E21 · Bit-extension length](docs/experiments/protocols.md#e21) — Vary how many bits the decoder extends at each step. E20 and E21 share one batch.
- [E22 · Timing estimation](docs/experiments/protocols.md#e22) — Compare timing estimates from peak spacing and a frequency-domain search on the same three-sender setup.

**What the discovery scorers learn**

- [E23 · Feature contributions](docs/experiments/protocols.md#e23) — Find which measurements most change the score gap between a correct candidate and its strongest competitor.
- [E24 · Learned versus heuristic decisions](docs/experiments/protocols.md#e24) — Compare candidate rank, start-time error, interval hits and downstream payload BER on paired events.

<a name="readme-training"></a>

## 🧠 Train the discovery scorers

The [training tutorial](docs/experiments/scorers.md) walks through the `train/` scripts, starting with a two-seed example that collects candidate start times, fits new weights and uses them in a decode.

<a name="readme-testbed"></a>

## 🔬 Testbed

If you’re building a molecular communication testbed, these two platforms are useful references.

| MoMA · Wang et al., ACM SIGCOMM 2023 | MIMIC · Walter et al., Nature Communications 2023 |
| --- | --- |
| <img src="docs/assets/testbeds/moma-line.jpg" width="425" alt="Four release points and one conductivity receiver on a single tube"><br><img src="docs/assets/testbeds/moma-fork.jpg" width="425" alt="Four release points along two branches that merge before the receiver"> | <img src="docs/assets/testbeds/mimic-platform.jpg" width="315" alt="MIMIC microfluidic platform with syringe pumps, tubing and an optical readout"> |
| Four transmitters share one conductivity receiver. The photos show the straight and forked channels. [MoMA](https://doi.org/10.1145/3603269.3604881) | Syringe pumps and a flow cell form a platform for chemical signal processing and optical detection. [MIMIC](https://doi.org/10.1038/s41467-023-42885-0) |

**Using your own setup with MolPeel?** [Decode a mixed recording](docs/testbed.md#decode-a-mixed-recording) or [fit a channel from an isolated pulse](docs/testbed.md#fit-a-channel-for-simulation). [Image credits and licenses](docs/testbed.md#image-credits)

<a name="readme-roadmap"></a>

## 🗺️ Roadmap

We welcome contributions from people building molecular communication testbeds, collecting traces, or developing decoders. Our goal is to make MolPeel useful across a wider range of physical channels and devices. A labeled recording from your setup, a model of your sensor's response, or a repeatable example of a packet collision would each give others something concrete to build on.

- [ ] **More realistic channels.** Model branching vessels, heartbeat-driven flow, and recirculation. Start with a single pulse released at different phases of a flow cycle and compare its arrival time and tail with a steady-flow recording. Add measured background noise and check whether a returning pulse is mistaken for a new transmitter.

- [ ] **Better decoding algorithms and channel models.** Can a learned scorer still find the right symbol interval and packet start on a channel it has never seen? Compare new candidate rankers with the four existing scorers on held-out links. For channel modeling, compare the current footprint fit with a model learned from isolated pulses. Measure both the error in the predicted tail and the payload BER when packets overlap. [Scorer experiments](docs/experiments/scorers.md) · [Footprint fitting](docs/footprint.md)

- [ ] **Richer communication protocols.** Extend the shared-preamble protocol to repeated reporting rounds and multiple molecule types. A first collision-resolution test would use two transmitters whose reporting periods occasionally overlap. Compare how many packets are recovered, missed, or counted twice when the senders share a molecule type and when the sensor can distinguish their types.

- [ ] **Measured datasets.** Build a small benchmark of openly licensed recordings, starting with isolated releases and a two-transmitter mixture recorded at the sensor. Include the sampling rate, sensor units, release times, and payloads. Pair each labeled recording with a replay command so contributors can compare decoders on the same samples. [Trace format and replay](docs/receiver.md)

- [ ] **More realistic transmitters and receivers.** Capture how pulse width, timing jitter, and variation in the amount released affect the transmitted waveform. Model sensor response time, saturation, and recovery on the receiving side. For a first check, compare the predicted peak heights and recovery time with a sensor recording of two closely spaced releases.

<a name="docs-index"></a>

## 📚 Documentation index

For a first run, start with the transmitter examples. If you already have a concentration recording, go straight to the sampled-trace guide.

**In this README** · [Installation and built-in demo](#readme-quick-start) · [Quick Use](#readme-quick-use) · [First signal](#readme-first-signal) · [Receiver walkthrough](#readme-receiver) · [Run an experiment](#readme-experiments) · [Train the discovery scorers](#readme-training) · [Testbed](#readme-testbed) · [Roadmap](#readme-roadmap) · [Citation](#readme-citation)

### 🧬 Examples and receiver tutorials

- [Quick Use with your own transmitters](docs/quick-use.md) — Choose payloads, timing and gain, tune the receiver in `config.py`, and check the recovered bits.
- [Decode two, three and four transmitters](docs/quickstart.md) — Install MolPeel, run each example, and compare the recovered payloads with the bits that were sent.
- [Build a mixed molecular signal](docs/build-mixture.md) — Set each transmitter's start time, symbol interval, and amplitude, then change how much the packets overlap.
- [Fit the first channel footprint](docs/footprint.md) — Use the first preamble to estimate symbol timing and inspect the predicted response to a single release.
- [Follow discovery and joint decoding](docs/joint-decoding.md) — Locate the third sender's preamble in the residual and trace how the decoder revisits overlapping bits.
- [Use MolPeel with a sampled trace](docs/receiver.md) — Load a single-column CSV, recover payloads from the command line or Python, and diagnose missing or incomplete packets.
- [Testbed guide](docs/testbed.md) — See the MoMA and MIMIC platforms, decode a sensor recording, or fit `chanParam` from an isolated pulse.

### 🧠 Training tutorials

- [Train the discovery scorers](docs/experiments/scorers.md) — Start here to see what each scorer learns and how the `train/` scripts collect and label candidates.
  - [Signal-start scorer](docs/experiments/scorers.md#signal-start-scorer) — Work through a two-seed example and compare predicted packet starts with their known start times.
  - [Extension prefilter](docs/experiments/scorers.md#extension-prefilter) — Train a model to choose which candidate bit sequences to keep.
  - [Symbol-interval ranker](docs/experiments/scorers.md#symbol-interval-ranker) — Rank proposed symbol spacings and check how often the true interval is among the top choices.
  - [Candidate-vote scorer](docs/experiments/scorers.md#candidate-vote-scorer) — Replay competing footprints and use the recovered payloads to label each candidate.
- [Use fitted weights in a decode](docs/experiments/scorers.md#try-fitted-weights-in-the-decoder) — Load the signal-start model and try it on a three-transmitter mixture.

### 🧪 Experiments and server setup

- [Experiment directory](benchmarks/README.md) — Choose E1–E24 by question and jump to the corresponding script and instructions.
- [Experiment protocols](docs/experiments/protocols.md) — Run a local example, choose a full grid or score an existing batch.
- [Benchmark settings and outputs](docs/experiments/guide.md) — Look up the original sweep conditions and CSV columns for E4, E6, E11–E13 and E17.
- [Server setup and checkpoints](docs/server.md) — Set worker counts, launch a long run and resume it where supported.

<a name="docs-reference"></a>

### ⚙️ Configuration and code reference

- [Configure a MolPeel run](docs/configuration.md) — Change an experiment's transmitter parameters or a receiver option in Python and check which framing settings must match.
  - [Settings reference](docs/settings-reference.md) — Look up a `molpeel.Settings` parameter by name to find its type, default, meaning, and source lines.
- [Python types and receiver API](docs/python-api.md) — Check array shapes, timing units, class inputs, and the framed bit strings returned by `decode()`.
- [Design and source code](docs/implementation.md) — Jump from a receiver operation to the source file and line that implement it, including footprint fitting, channel discovery, and joint decoding.

<a name="readme-citation"></a>

## 📖 Cite MolPeel

If you use MolPeel in your research, please use the following citation. [Citation formats](docs/citation.md)

```bibtex
@inproceedings{shen2027molpeel,
  author    = {Si Shen and Yuyang Yang and Jiaqi Zheng and Jie Wu and Guihai Chen and Li Sheng},
  title     = {Many-to-One Molecular Communication: Moving Beyond {X}-Division Multiple Access},
  booktitle = {IEEE INFOCOM},
  year      = {2027}
}
```

[Machine-readable citation](CITATION.cff) · [MIT license](LICENSE)
