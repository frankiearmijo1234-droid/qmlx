"""Circuit builder.

A `Circuit` records gate operations symbolically and runs them on a fresh
StateVector when `.run()` is called. This separates description from
execution, which is what most quantum frameworks (Qiskit, Cirq, PennyLane)
do, and makes circuits reusable, serializable, and inspectable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
from .simulator import StateVector


@dataclass
class Op:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    def __repr__(self):
        if self.params:
            p = ", ".join(f"{x:.4g}" for x in self.params)
            return f"{self.name}({p}) @ {list(self.qubits)}"
        return f"{self.name} @ {list(self.qubits)}"


@dataclass
class Circuit:
    n_qubits: int
    ops: list[Op] = field(default_factory=list)

    # ---- single-qubit ----
    def x(self, q): self.ops.append(Op("X", (q,))); return self
    def y(self, q): self.ops.append(Op("Y", (q,))); return self
    def z(self, q): self.ops.append(Op("Z", (q,))); return self
    def h(self, q): self.ops.append(Op("H", (q,))); return self
    def s(self, q): self.ops.append(Op("S", (q,))); return self
    def sdg(self, q): self.ops.append(Op("Sdg", (q,))); return self
    def t(self, q): self.ops.append(Op("T", (q,))); return self
    def tdg(self, q): self.ops.append(Op("Tdg", (q,))); return self
    def rx(self, theta, q): self.ops.append(Op("RX", (q,), (theta,))); return self
    def ry(self, theta, q): self.ops.append(Op("RY", (q,), (theta,))); return self
    def rz(self, theta, q): self.ops.append(Op("RZ", (q,), (theta,))); return self
    def phase(self, phi, q): self.ops.append(Op("Phase", (q,), (phi,))); return self

    # ---- two-qubit ----
    def cnot(self, control, target):
        self.ops.append(Op("CNOT", (control, target))); return self
    cx = cnot
    def cz(self, q1, q2):
        self.ops.append(Op("CZ", (q1, q2))); return self
    def swap(self, q1, q2):
        self.ops.append(Op("SWAP", (q1, q2))); return self

    # ---- execution ----
    def run(self) -> StateVector:
        """Execute the circuit and return the final state vector."""
        sv = StateVector(self.n_qubits)
        for op in self.ops:
            self._apply_op(sv, op)
        return sv

    @staticmethod
    def _apply_op(sv: StateVector, op: Op):
        name = op.name
        q = op.qubits
        p = op.params
        if name == "X": sv.x(q[0])
        elif name == "Y": sv.y(q[0])
        elif name == "Z": sv.z(q[0])
        elif name == "H": sv.h(q[0])
        elif name == "S": sv.s(q[0])
        elif name == "Sdg": sv.sdg(q[0])
        elif name == "T": sv.t(q[0])
        elif name == "Tdg": sv.tdg(q[0])
        elif name == "RX": sv.rx(p[0], q[0])
        elif name == "RY": sv.ry(p[0], q[0])
        elif name == "RZ": sv.rz(p[0], q[0])
        elif name == "Phase": sv.phase(p[0], q[0])
        elif name == "CNOT": sv.cnot(q[0], q[1])
        elif name == "CZ": sv.cz(q[0], q[1])
        elif name == "SWAP": sv.swap(q[0], q[1])
        else:
            raise ValueError(f"unknown op: {name}")

    def depth(self) -> int:
        """Approximate circuit depth (number of ops, not parallelized)."""
        return len(self.ops)

    def __repr__(self):
        body = "\n  ".join(repr(o) for o in self.ops)
        return f"Circuit(n_qubits={self.n_qubits}, ops=[\n  {body}\n])"
