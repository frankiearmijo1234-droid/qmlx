"""Quantum gate matrices.

All gates are returned as 2x2 (single-qubit) or 4x4 (two-qubit) arrays
in the active backend's complex64 dtype. Gates that take parameters
(rotations, phase) return a fresh matrix each call.

References:
- Nielsen & Chuang, "Quantum Computation and Quantum Information"
- https://en.wikipedia.org/wiki/List_of_quantum_logic_gates
"""

from __future__ import annotations

import math
from . import backend as _b


def I():
    """Identity gate."""
    return _b.array([[1, 0], [0, 1]])


def X():
    """Pauli-X (NOT) gate."""
    return _b.array([[0, 1], [1, 0]])


def Y():
    """Pauli-Y gate."""
    return _b.array([[0, -1j], [1j, 0]])


def Z():
    """Pauli-Z gate."""
    return _b.array([[1, 0], [0, -1]])


def H():
    """Hadamard gate."""
    s = 1.0 / math.sqrt(2.0)
    return _b.array([[s, s], [s, -s]])


def S():
    """Phase gate (sqrt(Z))."""
    return _b.array([[1, 0], [0, 1j]])


def Sdg():
    """Inverse phase gate."""
    return _b.array([[1, 0], [0, -1j]])


def T():
    """T gate (pi/8 gate, fourth root of Z)."""
    return _b.array([[1, 0], [0, math.cos(math.pi / 4) + 1j * math.sin(math.pi / 4)]])


def Tdg():
    """Inverse T gate."""
    return _b.array([[1, 0], [0, math.cos(math.pi / 4) - 1j * math.sin(math.pi / 4)]])


def RX(theta: float):
    """Rotation about X axis by angle theta."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return _b.array([[c, -1j * s], [-1j * s, c]])


def RY(theta: float):
    """Rotation about Y axis by angle theta."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return _b.array([[c, -s], [s, c]])


def RZ(theta: float):
    """Rotation about Z axis by angle theta."""
    e_neg = math.cos(theta / 2.0) - 1j * math.sin(theta / 2.0)
    e_pos = math.cos(theta / 2.0) + 1j * math.sin(theta / 2.0)
    return _b.array([[e_neg, 0], [0, e_pos]])


def Phase(phi: float):
    """Phase shift gate."""
    return _b.array([[1, 0], [0, math.cos(phi) + 1j * math.sin(phi)]])


def CNOT():
    """Controlled-NOT (CX) gate. Qubit ordering: [control, target].

    The 4x4 matrix acts on basis states ordered |00>, |01>, |10>, |11>.
    """
    return _b.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ]
    )


def CZ():
    """Controlled-Z gate."""
    return _b.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, -1],
        ]
    )


def SWAP():
    """SWAP gate."""
    return _b.array(
        [
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
        ]
    )


# Convenience map: name -> (callable, n_qubits, n_params)
SINGLE_QUBIT = {
    "I": (I, 1, 0),
    "X": (X, 1, 0),
    "Y": (Y, 1, 0),
    "Z": (Z, 1, 0),
    "H": (H, 1, 0),
    "S": (S, 1, 0),
    "Sdg": (Sdg, 1, 0),
    "T": (T, 1, 0),
    "Tdg": (Tdg, 1, 0),
    "RX": (RX, 1, 1),
    "RY": (RY, 1, 1),
    "RZ": (RZ, 1, 1),
    "Phase": (Phase, 1, 1),
}

TWO_QUBIT = {
    "CNOT": (CNOT, 2, 0),
    "CX": (CNOT, 2, 0),
    "CZ": (CZ, 2, 0),
    "SWAP": (SWAP, 2, 0),
}
