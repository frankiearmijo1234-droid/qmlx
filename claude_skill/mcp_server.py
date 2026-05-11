"""MCP server exposing qmlx to Claude Code.

Lets Claude Code (or any MCP-compatible client) build and run quantum
circuits on the user's machine via natural language.

Setup:
    pip install mcp
    # then add to your claude_desktop_config.json or claude code config:
    # see README.md for the full snippet

Run standalone for testing:
    python claude_skill/mcp_server.py
"""

from __future__ import annotations

import math
from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as e:
    raise ImportError(
        "mcp package not installed. Run: pip install mcp"
    ) from e

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qmlx import Circuit, backend


mcp = FastMCP("qmlx")


def _build_circuit(n_qubits: int, ops: list[dict]) -> Circuit:
    """Build a Circuit from a JSON-style list of op dicts.

    Each op has shape {"gate": "H", "qubits": [0], "params": []}.
    """
    c = Circuit(n_qubits)
    for op in ops:
        gate = op["gate"].upper()
        qubits = op.get("qubits", [])
        params = op.get("params", [])
        method_name = {
            "H": "h", "X": "x", "Y": "y", "Z": "z",
            "S": "s", "SDG": "sdg", "T": "t", "TDG": "tdg",
            "RX": "rx", "RY": "ry", "RZ": "rz", "PHASE": "phase",
            "CNOT": "cnot", "CX": "cnot", "CZ": "cz", "SWAP": "swap",
        }.get(gate)
        if method_name is None:
            raise ValueError(f"Unknown gate: {gate}")
        method = getattr(c, method_name)
        if gate in ("RX", "RY", "RZ", "PHASE"):
            method(params[0], qubits[0])
        elif gate in ("CNOT", "CX", "CZ", "SWAP"):
            method(qubits[0], qubits[1])
        else:
            method(qubits[0])
    return c


@mcp.tool()
def backend_info() -> dict:
    """Report which backend qmlx is using and basic capabilities.

    Returns: {"backend": "mlx"|"numpy", "max_qubits_recommended": int}
    """
    name = backend.name()
    return {
        "backend": name,
        "max_qubits_recommended": 28 if name == "mlx" else 22,
        "note": (
            "MLX backend uses Apple Silicon GPU via Metal."
            if name == "mlx"
            else "NumPy backend uses CPU only. Install MLX on Apple Silicon for GPU."
        ),
    }


@mcp.tool()
def run_circuit(n_qubits: int, ops: list[dict]) -> dict:
    """Build and run a quantum circuit, return the output probability distribution.

    Args:
        n_qubits: Number of qubits.
        ops: List of operations. Each op is a dict with:
             - gate: gate name (H, X, Y, Z, S, T, RX, RY, RZ, CNOT, CZ, SWAP, ...)
             - qubits: list of qubit indices the gate acts on
             - params: list of float parameters (for rotation gates)

    Example:
        run_circuit(2, [
            {"gate": "H", "qubits": [0]},
            {"gate": "CNOT", "qubits": [0, 1]}
        ])  # Bell state

    Returns: {"probabilities": [float, ...], "n_qubits": int, "n_ops": int,
              "backend": str}
    """
    if n_qubits < 1 or n_qubits > 28:
        raise ValueError(f"n_qubits must be in [1, 28], got {n_qubits}")
    c = _build_circuit(n_qubits, ops)
    sv = c.run()
    return {
        "probabilities": sv.probabilities().tolist(),
        "n_qubits": n_qubits,
        "n_ops": len(ops),
        "backend": backend.name(),
    }


@mcp.tool()
def sample_circuit(n_qubits: int, ops: list[dict], n_shots: int = 1000,
                   seed: int | None = None) -> dict:
    """Run a circuit and sample measurement outcomes.

    Returns a dict mapping basis-state bit strings to counts.
    """
    if n_qubits < 1 or n_qubits > 28:
        raise ValueError(f"n_qubits must be in [1, 28], got {n_qubits}")
    c = _build_circuit(n_qubits, ops)
    sv = c.run()
    samples = sv.sample(n_shots, seed=seed)
    counts: dict[str, int] = {}
    for s in samples:
        bits = format(int(s), f"0{n_qubits}b")
        counts[bits] = counts.get(bits, 0) + 1
    return {
        "counts": counts,
        "n_shots": n_shots,
        "n_qubits": n_qubits,
        "backend": backend.name(),
    }


@mcp.tool()
def bell_state() -> dict:
    """Run a 2-qubit Bell state circuit and return the probabilities.

    Quick demo to verify qmlx is working.
    """
    return run_circuit(2, [
        {"gate": "H", "qubits": [0]},
        {"gate": "CNOT", "qubits": [0, 1]},
    ])


@mcp.tool()
def ghz_state(n_qubits: int) -> dict:
    """Run an n-qubit GHZ state: (|0...0> + |1...1>) / sqrt(2)."""
    if n_qubits < 2 or n_qubits > 28:
        raise ValueError(f"n_qubits must be in [2, 28], got {n_qubits}")
    ops = [{"gate": "H", "qubits": [0]}]
    for q in range(n_qubits - 1):
        ops.append({"gate": "CNOT", "qubits": [q, q + 1]})
    return run_circuit(n_qubits, ops)


if __name__ == "__main__":
    mcp.run()
