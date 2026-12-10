<p align="center">
  <img src="docs/assets/molpeel-logo.png" width="320" alt="Four colored molecular pulse tails peeling away from one rainbow-shaped signal">
</p>

<h1 align="center">🌈 MolPeel: Many-to-One Molecular Communication Beyond X-Division Multiple Access</h1>

<p align="center"><a href="#readme-quick-start">Quick Start</a> · <a href="#docs-index">Documentation index</a></p>

**Molecular communication** uses molecules to carry a message from a transmitter to a receiver. In the left panel below, three transmitters at different tissue sites report local measurements by releasing molecules into the bloodstream. Blood flow carries the molecules downstream while diffusion spreads each pulse. The colored curves show each sender's contribution over time. The sensor measures their sum, shown in black.

**MolPeel** is a multiple-access framework for many-to-one molecular communication. When several in-body devices transmit at once, their signals overlap in a single concentration trace. Conventional X-division schemes distinguish senders by assigning them different molecule types, time slots, or codes. These assignments require advance coordination or additional signaling capabilities at the transmitter.

**MolPeel** builds on the observation that the shape and decay of a molecular pulse depend on the path it travels. Its algorithm uses these natural channel *footprints* to discover active links and jointly decode overlapping packets. In experiments on mixtures derived from microfluidic channel measurements, MolPeel recovered individual payloads from concurrent transmitters without assigning a separate signaling resource to each sender.

In the **molecular communication via diffusion (MCvD)** example on the right, each sender puts a shared preamble and verification bits ahead of its convolutionally encoded payload. It sends the packet using *on–off keying*, releasing a pulse of molecules for `1` and making no new release for `0`. In panel (a), MolPeel reconstructs Tx1's contribution to the mixture. Subtracting that prediction reveals Tx2's preamble in panel (b). MolPeel then jointly estimates the two coded streams, removes their prefixes, and applies Viterbi decoding to recover the original payloads.

🎉🎉🎉 Our paper *Many-to-One Molecular Communication: Moving Beyond X-Division Multiple Access* has been accepted to **IEEE INFOCOM 2027**!

<p align="center">
  <a href="docs/assets/communication-and-decoding.png">
    <img src="docs/assets/communication-and-decoding.png" width="920" alt="Left, three transmitters release molecules into the bloodstream and one sensor records their combined concentration. Right, MolPeel reconstructs Tx1 from a two-sender mixture in panel (a). Subtracting that reconstruction reveals Tx2's preamble in panel (b).">
  </a><br>
  <em>Paper Figures 1–2. Three senders share one sensor (left). Subtracting Tx1's fit reveals Tx2's preamble (right).</em>
</p>

<a name="readme-quick-start"></a>

## ⚡ Quick Start

This walkthrough takes you from a fresh installation to decoding a known mixture, following a packet through the receiver, and running a one-seed experiment. The examples run on a CPU with Python 3.10 or later. Start in the repository root and install MolPeel in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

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

Open `results/two.png` to see the second preamble emerge after the receiver subtracts the first stream's predicted signal. [Compare with the paper's example in the right panel](docs/assets/communication-and-decoding.png)

To decode the saved observation in a fresh process, supply the 16-bit payload length and a search limit of two transmitters.

```bash
python examples/decode_trace.py results/two.csv --payload-bits 16 --max-transmitters 2
```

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

The API guide lists the input and output types at each step. The configuration guides explain which parameters affect framing, estimation, and discovery. The paper-to-code map links each design in the paper to its implementation. [Python types and API](docs/python-api.md) · [Configuration tutorial](docs/configuration.md) · [Full settings reference](docs/settings-reference.md) · [Paper-to-code map](docs/paper-to-code.md)

<a name="readme-experiments"></a>

### 🧪 Run an experiment

Choose a benchmark below. To try the original payload-length experiment, first list its workload, then run just one 50-bit packet per sender with seed 7. The result is in `results/e2-first/bit_length_analysis.csv`. Omitting `--case`, `--seed` and `--trials` runs the original 18-length, 9,000-trial sweep. [Full and small runs for every experiment](docs/experiments/guide.md) · [Command-line parameters](docs/experiments/guide.md#command-line-parameters)

```bash
python docs/experiments/original.py E2 --list
python docs/experiments/original.py E2 --case 50-bits --seed 7 --trials 1 --out results/e2-first
```

- **E1 · Simultaneous transmitters.** Measure how many senders the receiver recovers and how accurately it decodes their packets. The original configuration uses four overlapping senders. Two- and three-sender runs use the same timing plan. [Run E1](docs/experiments/guide.md#e1-simultaneous-transmitters)

- **E2 · Payload length.** Send two overlapping packets at 18 payload lengths from 50 to 2,000 bits. Compare the fraction of runs that recover both channels and the accuracy of those runs. [Run E2](docs/experiments/guide.md#e2-payload-length)

- **E3 · Shared preamble.** Compare three seven-bit patterns with one and two transmitters. Inspect the per-transmitter accuracy to see which patterns help the receiver acquire overlapping signals. [Run E3](docs/experiments/guide.md#e3-shared-preamble)

- **E4 · SNR and symbol interval.** Sweep noise and symbol spacing for a single sender. Read packet loss alongside BER to see where successful decodes become rare. [Run E4](docs/experiments/guide.md#e4-snr-and-symbol-interval)

- **E5 · Second-transmitter sensitivity.** Hold the first sender fixed. Change the second sender’s timing or amplitude, then vary pairs of parameters together to see how they interact. [Run E5](docs/experiments/guide.md#e5-second-transmitter-sensitivity)

- **E6 · Known-timing footprint diagnostic.** Give the estimator the timings of four transmitters. Inspect the fitted and clean responses side by side to see where the correction improves shape or peak alignment. [Run E6](docs/experiments/guide.md#e6-known-timing-footprint-diagnostic)

The smaller tutorial protocol has a separate runner, common BER summaries and per-trial checkpoints. For a local check, the default profile uses one worker and one numerical thread. Both launchers accept a separate CPU profile for full sweeps on a server. [Tutorial run and output](docs/experiments/guide.md#start-with-one-seed) · [Configure server workers](docs/server.md)

<a name="readme-roadmap"></a>

## 🗺️ Roadmap

We welcome contributions from people building molecular communication testbeds, collecting traces, or developing decoders. Our goal is to make MolPeel useful across a wider range of physical channels and devices. A labeled recording from your setup, a model of your sensor's response, or a repeatable example of a packet collision would each give others something concrete to build on.

- [ ] **More realistic channels.** Model branching vessels, heartbeat-driven flow, and recirculation. Start with a single pulse released at different phases of a flow cycle and compare its arrival time and tail with a steady-flow recording. Add measured background noise and check whether a returning pulse is mistaken for a new transmitter.

- [ ] **Richer communication protocols.** Extend the shared-preamble protocol to repeated reporting rounds and multiple molecule types. A first collision-resolution test would use two transmitters whose reporting periods occasionally overlap. Compare how many packets are recovered, missed, or counted twice when the senders share a molecule type and when the sensor can distinguish their types.

- [ ] **Measured datasets.** Build a small benchmark of openly licensed recordings, starting with isolated releases and a two-transmitter mixture recorded at the sensor. Include the sampling rate, sensor units, release times, and payloads. Pair each labeled recording with a replay command so contributors can compare decoders on the same samples. [Trace format and replay](docs/receiver.md)

- [ ] **More realistic transmitters and receivers.** Capture how pulse width, timing jitter, and variation in the amount released affect the transmitted waveform. Model sensor response time, saturation, and recovery on the receiving side. For a first check, compare the predicted peak heights and recovery time with a sensor recording of two closely spaced releases.

<a name="docs-index"></a>

## 📚 Documentation index

For a first run, start with the transmitter examples. If you already have a concentration recording, go straight to the sampled-trace guide.

**In this README** · [Installation](#readme-quick-start) · [First signal](#readme-first-signal) · [Receiver walkthrough](#readme-receiver) · [Run an experiment](#readme-experiments) · [Roadmap](#readme-roadmap) · [Citation](#readme-citation)

### 🧬 Examples and receiver tutorials

- [Decode two, three and four transmitters](docs/quickstart.md) — Install MolPeel, run each example, and compare the recovered payloads with the bits that were sent.
- [Build a mixed molecular signal](docs/build-mixture.md) — Set each transmitter's start time, symbol interval, and amplitude, then change how much the packets overlap.
- [Fit the first channel footprint](docs/footprint.md) — Use the first preamble to estimate symbol timing and inspect the predicted response to a single release.
- [Follow discovery and joint decoding](docs/joint-decoding.md) — Locate the third sender's preamble in the residual and trace how the decoder revisits overlapping bits.
- [Use MolPeel with a sampled trace](docs/receiver.md) — Load a single-column CSV, recover payloads from the command line or Python, and diagnose missing or incomplete packets.

### 🧪 Experiments and server setup

- [Run the six experiments](docs/experiments/guide.md) — Find the question, conditions, and commands for each experiment, then look up the fields in the results.
  - Jump to [E1 sender count](docs/experiments/guide.md#e1-simultaneous-transmitters) · [E2 payload length](docs/experiments/guide.md#e2-payload-length) · [E3 shared preamble](docs/experiments/guide.md#e3-shared-preamble) · [E4 SNR and symbol interval](docs/experiments/guide.md#e4-snr-and-symbol-interval) · [E5 second-sender sensitivity](docs/experiments/guide.md#e5-second-transmitter-sensitivity) · [E6 footprint error](docs/experiments/guide.md#e6-known-timing-footprint-diagnostic).
  - [Configure CPU workers and resume long experiments](docs/server.md) — Divide your CPU allocation among trials, decoder workers, and numerical-library threads. Launch original benchmarks on Linux or Slurm and resume checkpointed tutorial runs.

<a name="docs-reference"></a>

### ⚙️ Configuration and code reference

- [Configure a MolPeel run](docs/configuration.md) — Change an experiment's transmitter parameters or a receiver option in Python and check which framing settings must match.
  - [Settings reference](docs/settings-reference.md) — Look up a `molpeel.Settings` parameter by name to find its type, default, meaning, and source lines.
- [Python types and receiver API](docs/python-api.md) — Check array shapes, timing units, class inputs, and the framed bit strings returned by `decode()`.
- [From the paper to the implementation](docs/paper-to-code.md) — Jump from a design in the paper to the source file and line that implement it, including footprint fitting, channel discovery, and joint decoding.

<a name="readme-citation"></a>

## 📖 Cite MolPeel

If you use MolPeel in your research, please cite our INFOCOM paper.

```bibtex
@inproceedings{shen2027molpeel,
  author    = {Si Shen and Yuyang Yang and Jiaqi Zheng and Jie Wu and Guihai Chen and Li Sheng},
  title     = {Many-to-One Molecular Communication: Moving Beyond {X}-Division Multiple Access},
  booktitle = {IEEE INFOCOM},
  year      = {2027}
}
```

[Machine-readable citation](CITATION.cff) · [MIT license](LICENSE)
