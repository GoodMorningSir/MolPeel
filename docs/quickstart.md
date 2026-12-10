# Decode two, three and four transmitters

[README home](../README.md) › [Documentation index](../README.md#docs-index) › [Decode your first molecular signal](../README.md#readme-first-signal)

Each example creates a single concentration series, discovers its channels and checks every recovered information bit against the sent payload. Run the commands from the checkout root. Python 3.10 or newer and a CPU are sufficient.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

In Windows PowerShell activate the environment with `.\.venv\Scripts\Activate.ps1`. Installing the checkout makes the same package available to the examples and experiment driver. To check the installation, run `python -c "from molpeel import __version__ as v; print(v)"`.

## Generate the observations

Run whichever example you want. Four-way discovery searches a larger set of joint bit hypotheses and can take longer.

```bash
python examples/basic_pipeline.py --transmitters 2 --output results/two.png --save-trace results/two.csv
python examples/basic_pipeline.py --transmitters 3 --output results/three.png --save-trace results/three.csv
python examples/basic_pipeline.py --transmitters 4 --output results/four.png --save-trace results/four.csv
```

The first N rows in this table describe the N-transmitter example. All use seed 7 and unit amplitude. Compare each printed `sent` and `recovered` pair with the last column.

| Tx | Start on input clock (samples) | Samples per coded symbol | Expected 16-bit payload |
| --- | ---: | ---: | --- |
| 1 | 56 | 14 | `0101001101011010` |
| 2 | 859 | 17 | `1001001101100101` |
| 3 | 1133 | 21 | `0010110111000110` |
| 4 | 1469 | 24 | `1110001010010110` |

In the three-transmitter example all three packets are active on input samples `[1133, 1638)`. The four-way intersection is `[1469, 1638)`. In the saved plot, locate each new preamble and inspect the remaining signal after subtracting earlier reconstructed channels. Add `--verbose` to watch discoveries.

## Decode the file in a fresh process

```bash
python examples/decode_trace.py results/three.csv --payload-bits 16 --max-transmitters 3
python examples/decode_trace.py results/four.csv --payload-bits 16 --max-transmitters 4
```

Each invocation reads a one-column observation. The receiver estimates timing from that observation. Its output reports a start relative to the **aligned receiver clock**, samples per symbol, and the recovered payload. The Tx start offsets above are on the original input clock. [Read a sensor CSV](receiver.md) · [Construct your own mixture](build-mixture.md)

## Check the installation

```bash
python -m unittest discover -s tests
```

This checks package imports, receiver entry points, coding utilities and receiver state handling. The multi-transmitter examples above exercise complete packets. [Example implementation](../examples/basic_pipeline.py)

---

[Back to the first example](../README.md#readme-first-signal) · [Documentation index](../README.md#docs-index) · [README home](../README.md)
