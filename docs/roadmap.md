# Roadmap

[README home](../README.md) › [Documentation index](../README.md#docs-index)

We welcome contributions from people building molecular communication testbeds, collecting traces, or developing decoders. Our goal is to make MolPeel useful across a wider range of physical channels and devices. A labeled recording from your setup, a model of your sensor's response, or a repeatable example of a packet collision would each give others something concrete to build on.

- [ ] **More realistic channels.** Model branching vessels, heartbeat-driven flow, and recirculation. Start with a single pulse released at different phases of a flow cycle and compare its arrival time and tail with a steady-flow recording. Add measured background noise and check whether a returning pulse is mistaken for a new transmitter.

- [ ] **Better decoding algorithms and channel models.** Can a learned scorer still find the right symbol interval and packet start on a channel it has never seen? Compare new candidate rankers with the four existing scorers on held-out links. For channel modeling, compare the current footprint fit with a model learned from isolated pulses. Measure both the error in the predicted tail and the payload BER when packets overlap. [Scorer experiments](experiments/scorers.md) · [Footprint fitting](footprint.md)

- [ ] **Richer communication protocols.** Extend the shared-preamble protocol to repeated reporting rounds and multiple molecule types. A first collision-resolution test would use two transmitters whose reporting periods occasionally overlap. Compare how many packets are recovered, missed, or counted twice when the senders share a molecule type and when the sensor can distinguish their types.

- [ ] **Measured datasets.** Build a small benchmark of openly licensed recordings, starting with isolated releases and a two-transmitter mixture recorded at the sensor. Include the sampling rate, sensor units, release times, and payloads. Pair each labeled recording with a replay command so contributors can compare decoders on the same samples. [Trace format and replay](receiver.md)

- [ ] **More realistic transmitters and receivers.** Capture how pulse width, timing jitter, and variation in the amount released affect the transmitted waveform. Model sensor response time, saturation, and recovery on the receiving side. For a first check, compare the predicted peak heights and recovery time with a sensor recording of two closely spaced releases.

[README home](../README.md) › [Documentation index](../README.md#docs-index)
