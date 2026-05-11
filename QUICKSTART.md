# Pushing qmlx to GitHub

This file is the operator manual for getting the project online.

## Step 1: Verify it works on your Mac

```bash
cd qmlx
pip install -e ".[dev]"
pytest                     # all 78 tests should pass on NumPy
pip install mlx
QMLX_BACKEND=mlx pytest    # all 78 should pass on MLX too
```

If the MLX run is slower than NumPy, that's normal at small qubit counts —
the kernel-launch overhead dominates. Run the benchmark to see where MLX
takes the lead:

```bash
python benchmarks/benchmark.py --max-qubits 22
QMLX_BACKEND=numpy python benchmarks/benchmark.py --max-qubits 22 --out benchmarks/numpy_results.json
QMLX_BACKEND=mlx python benchmarks/benchmark.py --max-qubits 22 --out benchmarks/mlx_results.json
```

## Step 2: Update the README with your real numbers

After you run benchmarks on your actual Mac, replace the placeholder
table in `README.md` with what you measured. Include both backends.
Honest numbers > big numbers. Recruiters read READMEs carefully.

Search-and-replace `frankiearmijo1234-droid` everywhere in:
- `README.md`
- `pyproject.toml`
- `.github/workflows/tests.yml` (badge URL)

Update the email in `pyproject.toml`.

## Step 3: First commit

```bash
git init
git add .
git commit -m "Initial commit: qmlx v0.1.0

- State-vector quantum simulator with NumPy/MLX backends
- 78 passing tests including Grover's, QFT, Deutsch-Jozsa
- Benchmark script with reproducible results
- MCP server for Claude Code integration"
```

## Step 4: Create the GitHub repo

On github.com, create a new public repo named `qmlx`. Then:

```bash
git branch -M main
git remote add origin https://github.com/frankiearmijo1234-droid/qmlx.git
git push -u origin main
```

## Step 5: Verify CI passes

Go to the Actions tab on GitHub. The `tests` workflow should run on
push and pass on Linux + macOS + Windows × Python 3.10/3.11/3.12.
If anything red, fix before sharing the link.

## Step 6: Polish for resume use

Add to your GitHub profile pinned repos. Expected description:
> Quantum state-vector simulator for Apple Silicon, built on MLX. 78 tests, benchmarks vs NumPy, MCP server for Claude Code.

## Step 7: Optional — publish to PyPI

Once you're confident the API is stable:

```bash
pip install build twine
python -m build
twine upload dist/*
```

That gives anyone `pip install qmlx`. Don't rush this — name on PyPI
is permanent.
