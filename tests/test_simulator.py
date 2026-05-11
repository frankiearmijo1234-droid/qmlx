"""Tests for the StateVector simulator.

Strategy: cross-check qmlx's tensor-contraction implementation against a
naive direct full-matrix construction. If they agree on randomized circuits,
the contraction logic is correct.
"""

import math
import numpy as np
import pytest

from qmlx import StateVector, Circuit, gates, backend


def to_np(x):
    return backend.to_numpy(x)


# ---------- Reference: build full unitaries explicitly ----------


def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def expand_1q_gate(U_2x2, qubit, n):
    """Build the full 2^n x 2^n unitary for a 1-qubit gate on `qubit`."""
    I = np.eye(2)
    mats = [U_2x2 if i == qubit else I for i in range(n)]
    return kron_list(mats)


def expand_cnot(control, target, n):
    """Build full 2^n x 2^n CNOT acting on (control, target)."""
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        # bit ordering: bit `q` of basis index i is (i >> (n-1-q)) & 1
        c = (i >> (n - 1 - control)) & 1
        if c == 0:
            U[i, i] = 1
        else:
            # flip target bit
            j = i ^ (1 << (n - 1 - target))
            U[j, i] = 1
    return U


def expand_cz(q1, q2, n):
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        b1 = (i >> (n - 1 - q1)) & 1
        b2 = (i >> (n - 1 - q2)) & 1
        U[i, i] = -1 if (b1 == 1 and b2 == 1) else 1
    return U


def expand_swap(q1, q2, n):
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        b1 = (i >> (n - 1 - q1)) & 1
        b2 = (i >> (n - 1 - q2)) & 1
        if b1 == b2:
            U[i, i] = 1
        else:
            j = i ^ (1 << (n - 1 - q1)) ^ (1 << (n - 1 - q2))
            U[j, i] = 1
    return U


# ---------- Tests of single, known states ----------


def test_initial_state_is_zero():
    sv = StateVector(3)
    p = sv.probabilities()
    assert p[0] == pytest.approx(1.0, abs=1e-6)
    assert p[1:].sum() == pytest.approx(0.0, abs=1e-6)


def test_X_flips_zero_to_one():
    sv = StateVector(1).x(0)
    p = sv.probabilities()
    assert p[0] == pytest.approx(0.0, abs=1e-6)
    assert p[1] == pytest.approx(1.0, abs=1e-6)


def test_H_creates_plus_state():
    sv = StateVector(1).h(0)
    p = sv.probabilities()
    np.testing.assert_allclose(p, [0.5, 0.5], atol=1e-6)


def test_HXH_eq_Z():
    """H X H = Z, so H X H |0> = |0>."""
    sv = StateVector(1).h(0).x(0).h(0)
    p = sv.probabilities()
    np.testing.assert_allclose(p, [1.0, 0.0], atol=1e-6)


def test_bell_state():
    """H(0) CNOT(0,1) |00> = (|00> + |11>)/sqrt(2)."""
    sv = Circuit(2).h(0).cnot(0, 1).run()
    s = to_np(sv.state())
    expected = np.array([1, 0, 0, 1]) / math.sqrt(2)
    np.testing.assert_allclose(s, expected, atol=1e-6)


def test_ghz_3():
    sv = Circuit(3).h(0).cnot(0, 1).cnot(1, 2).run()
    p = sv.probabilities()
    expected = np.zeros(8)
    expected[0] = 0.5
    expected[7] = 0.5  # |111>
    np.testing.assert_allclose(p, expected, atol=1e-6)


def test_ghz_5():
    n = 5
    c = Circuit(n).h(0)
    for i in range(n - 1):
        c.cnot(i, i + 1)
    sv = c.run()
    p = sv.probabilities()
    expected = np.zeros(2**n)
    expected[0] = 0.5
    expected[-1] = 0.5
    np.testing.assert_allclose(p, expected, atol=1e-6)


def test_bell_then_uncompute():
    """H(0) CNOT(0,1) CNOT(0,1) H(0) = I, returns to |00>."""
    sv = Circuit(2).h(0).cnot(0, 1).cnot(0, 1).h(0).run()
    p = sv.probabilities()
    expected = np.zeros(4)
    expected[0] = 1.0
    np.testing.assert_allclose(p, expected, atol=1e-6)


def test_swap_actually_swaps():
    """Prepare |01> then SWAP -> |10>."""
    sv = StateVector(2).x(1)
    p = sv.probabilities()
    assert p[1] == pytest.approx(1.0, abs=1e-6)  # |01>
    sv.swap(0, 1)
    p = sv.probabilities()
    assert p[2] == pytest.approx(1.0, abs=1e-6)  # |10>


def test_rotation_RY_to_plus():
    """RY(pi/2) |0> = (|0> + |1>) / sqrt(2)."""
    sv = StateVector(1).ry(math.pi / 2, 0)
    s = to_np(sv.state())
    expected = np.array([1, 1]) / math.sqrt(2)
    np.testing.assert_allclose(np.abs(s) ** 2, np.abs(expected) ** 2, atol=1e-6)


def test_norm_preserved_after_random_circuit():
    rng = np.random.default_rng(42)
    n = 5
    sv = StateVector(n)
    for _ in range(50):
        op = rng.choice(["h", "x", "y", "z", "rx", "ry", "rz", "cnot", "cz", "swap"])
        if op in ("cnot", "cz", "swap"):
            q1, q2 = rng.choice(n, 2, replace=False)
            getattr(sv, op)(int(q1), int(q2))
        elif op in ("rx", "ry", "rz"):
            theta = float(rng.uniform(0, 2 * math.pi))
            q = int(rng.integers(0, n))
            getattr(sv, op)(theta, q)
        else:
            q = int(rng.integers(0, n))
            getattr(sv, op)(q)
    s = to_np(sv.state())
    norm = np.linalg.norm(s)
    assert norm == pytest.approx(1.0, abs=1e-5)


# ---------- Cross-check: simulator vs full-matrix reference ----------


def apply_full_matrix_ref(ops, n):
    """Reference: build the global unitary by Kronecker products and apply
    to |0...0>. Slow but transparently correct."""
    U_total = np.eye(2**n, dtype=complex)
    for op in ops:
        name, qubits, params = op
        if name in ("X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg"):
            g = to_np(getattr(gates, name)())
            U = expand_1q_gate(g, qubits[0], n)
        elif name in ("RX", "RY", "RZ", "Phase"):
            g = to_np(getattr(gates, name)(params[0]))
            U = expand_1q_gate(g, qubits[0], n)
        elif name == "CNOT":
            U = expand_cnot(qubits[0], qubits[1], n)
        elif name == "CZ":
            U = expand_cz(qubits[0], qubits[1], n)
        elif name == "SWAP":
            U = expand_swap(qubits[0], qubits[1], n)
        else:
            raise ValueError(name)
        U_total = U @ U_total
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    return U_total @ state


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 123])
def test_random_circuit_matches_reference_n3(seed):
    n = 3
    rng = np.random.default_rng(seed)
    ops = []
    c = Circuit(n)
    for _ in range(15):
        op = rng.choice(["h", "x", "y", "z", "s", "t", "rx", "ry", "rz",
                          "cnot", "cz", "swap"])
        if op in ("cnot", "cz", "swap"):
            q1, q2 = rng.choice(n, 2, replace=False)
            q1, q2 = int(q1), int(q2)
            getattr(c, op)(q1, q2)
            ref_name = {"cnot": "CNOT", "cz": "CZ", "swap": "SWAP"}[op]
            ops.append((ref_name, (q1, q2), ()))
        elif op in ("rx", "ry", "rz"):
            theta = float(rng.uniform(0, 2 * math.pi))
            q = int(rng.integers(0, n))
            getattr(c, op)(theta, q)
            ref_name = op.upper()
            ops.append((ref_name, (q,), (theta,)))
        else:
            q = int(rng.integers(0, n))
            getattr(c, op)(q)
            ref_name = op.upper() if op != "s" else "S"
            ops.append((ref_name, (q,), ()))
    sv = c.run()
    actual = to_np(sv.state())
    expected = apply_full_matrix_ref(ops, n)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_random_circuit_matches_reference_n5(seed):
    n = 5
    rng = np.random.default_rng(seed)
    ops = []
    c = Circuit(n)
    for _ in range(20):
        op = rng.choice(["h", "x", "rx", "ry", "rz", "cnot", "cz"])
        if op in ("cnot", "cz"):
            q1, q2 = rng.choice(n, 2, replace=False)
            q1, q2 = int(q1), int(q2)
            getattr(c, op)(q1, q2)
            ops.append((op.upper(), (q1, q2), ()))
        elif op in ("rx", "ry", "rz"):
            theta = float(rng.uniform(0, 2 * math.pi))
            q = int(rng.integers(0, n))
            getattr(c, op)(theta, q)
            ops.append((op.upper(), (q,), (theta,)))
        else:
            q = int(rng.integers(0, n))
            getattr(c, op)(q)
            ops.append((op.upper(), (q,), ()))
    sv = c.run()
    actual = to_np(sv.state())
    expected = apply_full_matrix_ref(ops, n)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


# ---------- Sampling and expectation values ----------


def test_sample_bell_state():
    """Bell state should yield only 00 (idx 0) or 11 (idx 3) outcomes."""
    sv = Circuit(2).h(0).cnot(0, 1).run()
    samples = sv.sample(2000, seed=0)
    unique = set(samples.tolist())
    assert unique.issubset({0, 3})
    # Roughly 50/50
    frac_zero = float(np.mean(samples == 0))
    assert 0.4 < frac_zero < 0.6


def test_expectation_z_basis_states():
    sv = StateVector(2)  # |00>
    assert sv.expectation_z(0) == pytest.approx(1.0, abs=1e-6)
    assert sv.expectation_z(1) == pytest.approx(1.0, abs=1e-6)
    sv.x(0)  # |10>
    assert sv.expectation_z(0) == pytest.approx(-1.0, abs=1e-6)
    assert sv.expectation_z(1) == pytest.approx(1.0, abs=1e-6)


def test_expectation_z_plus_state():
    sv = StateVector(1).h(0)
    assert sv.expectation_z(0) == pytest.approx(0.0, abs=1e-6)
