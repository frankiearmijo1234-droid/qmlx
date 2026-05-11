# qmlx

**A quantum state-vector simulator for Apple Silicon, built on MLX. Pip-installable, with a NumPy fallback so it works everywhere.**

[![tests](https://github.com/frankiearmijo1234-droid/qmlx/actions/workflows/tests.yml/badge.svg)](https://github.com/frankiearmijo1234-droid/qmlx/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

`qmlx` is a small, readable, well-tested quantum circuit simulator. It uses [MLX](https://github.com/ml-explore/mlx) on Apple Silicon for GPU acceleration via Metal (without writing shaders), and falls back to NumPy on every other platform so you can develop and run tests anywhere.

It is **not** a quantum-computer-speed-up tool, **not** a trading platform, and **not** "quantum-inspired" anything. It's a classical simulator of quantum circuits, like `qsimcirq` or PennyLane's `lightning.qubit`, that happens to take advantage of Apple's unified memory architecture.

## Why this exists

Most high-performance quantum simulators assume a discrete NVIDIA GPU and CUDA. On a Mac, you're stuck on CPU. `qmlx` fills that gap by using MLX, Apple's native ML framework, so the GPU on M-series chips actually gets used. Because CPU and GPU share unified memory, there are no host↔device copies — the state vector lives in one place.

## Install

```bash
pip install qmlx                  # fallback: NumPy backend
pip install "qmlx[mlx]"           # Apple Silicon: also installs mlx for GPU
```

## Hello world

```python
from qmlx import Circuit

# Bell state: (|00> + |11>) / sqrt(2)
sv = Circuit(2).h(0).cnot(0, 1).run()

print(sv.probabilities())   # [0.5, 0, 0, 0.5]
print(sv.sample(1000, seed=0))
```

## Algorithms

Three canonical algorithms ship as runnable examples:

```bash
python examples/01_bell_and_ghz.py   # entanglement
python examples/02_grover.py         # unstructured search
python examples/03_qft.py            # quantum Fourier transform
```

Output of `02_grover.py` (3 qubits, target = `|101>`):

```
iters   P(target)
----------------------
    0      0.1250
    1      0.7812
    2      0.9453    <- optimal: round(pi/4 * sqrt(8)) = 2
    3      0.3301
```

## Supported gates

| Single-qubit | Two-qubit |
| --- | --- |
| `H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`, `Tdg` | `CNOT` (alias `CX`), `CZ`, `SWAP` |
| `RX(θ)`, `RY(θ)`, `RZ(θ)`, `Phase(φ)` |  |

Three-qubit gates like Toffoli are supported via decomposition into CNOTs and T gates (see `examples/02_grover.py`).

## Testing

```bash
pytest                               # 78 tests, fast
QMLX_BACKEND=numpy pytest            # force NumPy
```

The test suite includes:

- **Gate algebra**: unitarity for every gate, Pauli relations, S² = Z, T⁴ = Z, [X, Y] = 2iZ.
- **Cross-checks**: random circuits compared against a slow-but-transparent direct Kronecker-product reference. If they agree, the tensor-contraction implementation is right.
- **Algorithms**: Grover's search amplifies the marked state to >90%; QFT matches the exact analytical Fourier matrix on every basis state; Deutsch–Jozsa correctly distinguishes constant from balanced functions.

## Benchmarks

Run yourself:

```bash
python benchmarks/benchmark.py --max-qubits 22
```

Sample run (NumPy backend, ordinary Linux container, no GPU):

| n  | gate ops | total time | µs/op  | state size |
| -- | -------- | ---------- | ------ | ---------- |
|  4 |    75    | 1.6 ms     |   21   | 0.00 MB    |
|  8 |   155    | 4.1 ms     |   27   | 0.00 MB    |
| 12 |   235    | 8.9 ms     |   38   | 0.03 MB    |
| 16 |   315    | 87 ms      |  277   | 0.50 MB    |

If you run this on a Mac with MLX and want to PR your numbers into the README, please do.

## Architecture

```
qmlx/
├── qmlx/
│   ├── backend.py     # MLX-or-NumPy selection
│   ├── gates.py       # gate matrices
│   ├── simulator.py   # tensor-contraction state-vector simulator
│   └── circuit.py     # symbolic Circuit builder
├── tests/             # 78 tests
├── examples/          # Bell, Grover, QFT
├── benchmarks/        # benchmark script + results.json
└── claude_skill/
    └── mcp_server.py  # MCP server for Claude Code
```

The state is held as a tensor of shape `(2,)*n` with one axis per qubit. A 1-qubit gate is applied with `tensordot` against that qubit's axis (`O(2^n)` time, no big matrix construction). A 2-qubit gate reshapes its 4×4 matrix to `(2,2,2,2)` and contracts the two relevant axes. This is the standard textbook approach but written cleanly enough to learn from.

The backend abstraction means the simulator code uses array operations (`tensordot`, `transpose`, `reshape`) that are identical between NumPy and MLX. Switching backends is a one-line import change at startup.

## Memory

State-vector simulation uses `2^n × 8 bytes` (complex64). Practical limits on common Macs:

| n  | state size | Mac      |
| -- | ---------- | -------- |
| 25 |  256 MB    | any M-series |
| 28 |  2 GB      | 16 GB+   |
| 30 |  8 GB      | 32 GB+   |

`qmlx` caps `n_qubits` at 30 to prevent thrashing. Edit `simulator.py` if you really mean to go higher.

## Use with Claude Code

Add `qmlx` as an MCP tool:

```json
{
  "mcpServers": {
    "qmlx": {
      "command": "python3",
      "args": ["/absolute/path/to/qmlx/claude_skill/mcp_server.py"]
    }
  }
}
```

Then you can ask Claude Code things like:

> Run a 5-qubit GHZ state on qmlx and show me the probability distribution.
> Build a 4-qubit QFT circuit, run it on |0101>, and tell me what you see.

The MCP server exposes: `backend_info`, `run_circuit`, `sample_circuit`, `bell_state`, `ghz_state`.

## Roadmap

- [ ] Multi-qubit (3+) controlled gates as a first-class API
- [ ] Density-matrix simulator with noise channels
- [ ] PennyLane plugin (`device="qmlx.statevector"`)
- [ ] OpenQASM 2.0 parser
- [ ] Distributed simulation across Apple devices via `mx.distributed`

## Honest comparisons

- [`qsimcirq`](https://github.com/quantumlib/qsim) (Google): faster on x86 with CUDA; on macOS, CPU-only — `qmlx` is the GPU option there.
- [`PennyLane lightning.qubit`](https://pennylane.ai/): mature, well-optimized C++ CPU simulator. `qmlx` is smaller and uses Apple GPU.
- [`QuantRS2`](https://github.com/cool-japan/quantrs): Rust, ambitious. `qmlx` is Python and trivial to read.
- [`osxQuantum`](https://boltzmannentropy.github.io/osxQ/): closed-source binary. `qmlx` is permissively MIT-licensed and source-available.

## License

MIT. See [LICENSE](LICENSE).

## Contributing

PRs welcome. The code base is intentionally small — please keep it that way. Each module should fit on a screen or two. Add a test for any new gate or feature.
