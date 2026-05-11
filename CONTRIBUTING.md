# Contributing to qmlx

PRs welcome. The goal is to keep this repo small, readable, and correct.

## Development setup

```bash
git clone https://github.com/frankiearmijo1234-droid/qmlx
cd qmlx
pip install -e ".[dev]"
pytest
```

On Apple Silicon, also install MLX to test the GPU path:

```bash
pip install mlx
QMLX_BACKEND=mlx pytest
```

## Adding a gate

1. Add the matrix to `qmlx/gates.py`.
2. Add a unitarity test and one identity test (e.g. `gate^2 = I`) to `tests/test_gates.py`.
3. Add a `StateVector` method in `qmlx/simulator.py` and a `Circuit` method in `qmlx/circuit.py`.
4. Cross-check it in the random-circuit reference test in `tests/test_simulator.py`.

## Adding an example

Examples should be runnable as `python examples/NN_name.py` with no extra setup beyond the package itself, and should print human-readable output.

## Style

- One module per concern, each readable end to end.
- Prefer explicit code over clever code.
- Tests are the documentation.
