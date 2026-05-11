"""Tests of canonical quantum algorithms.

If these pass, the simulator can run real quantum algorithms correctly.
These are the tests that reviewers and recruiters will look for.
"""

import math
import numpy as np
import pytest

from qmlx import Circuit, StateVector, backend


def to_np(x):
    return backend.to_numpy(x)


# ---------- Quantum Fourier Transform ----------


def qft(n: int, swap: bool = True) -> Circuit:
    """Standard QFT circuit on n qubits.

    Decomposes into H and controlled-phase rotations. Bit-reversal SWAPs
    at the end give the canonical convention where QFT|x> = (1/sqrt(N))
    sum_y exp(2 pi i x y / N) |y>.
    """
    c = Circuit(n)
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            theta = math.pi / (2 ** (k - j))
            # Controlled phase: CR_k. Decompose as
            #   CP(theta) = diag(1,1,1,e^{i theta})
            # We build it from CNOT and Phase gates.
            # Simpler: use CZ-equivalent with rotations.
            # Actually for a simple sim we can do:
            #   controlled-Phase(theta) on (control=k, target=j) =
            #   Phase(theta/2) on k; CNOT(k,j); Phase(-theta/2) on j;
            #   CNOT(k,j); Phase(theta/2) on j
            # This is the standard decomposition.
            c.phase(theta / 2, k)
            c.cnot(k, j)
            c.phase(-theta / 2, j)
            c.cnot(k, j)
            c.phase(theta / 2, j)
    if swap:
        for i in range(n // 2):
            c.swap(i, n - 1 - i)
    return c


def qft_matrix_reference(n: int) -> np.ndarray:
    """The exact 2^n x 2^n QFT matrix."""
    N = 2**n
    omega = np.exp(2j * math.pi / N)
    M = np.array([[omega ** (j * k) for k in range(N)] for j in range(N)],
                 dtype=complex) / math.sqrt(N)
    return M


@pytest.mark.parametrize("n", [2, 3, 4])
def test_qft_on_zero_state(n):
    """QFT|0...0> = (1/sqrt(N)) sum_y |y>: uniform superposition."""
    sv = qft(n).run()
    p = sv.probabilities()
    expected = np.full(2**n, 1.0 / (2**n))
    np.testing.assert_allclose(p, expected, atol=1e-5)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_qft_on_basis_state(n):
    """QFT|x> equals the column x of the QFT matrix (up to global phase)."""
    QFT = qft_matrix_reference(n)
    for x in range(2**n):
        c = Circuit(n)
        # Prepare |x> by flipping appropriate qubits (q0 is MSB)
        for q in range(n):
            if (x >> (n - 1 - q)) & 1:
                c.x(q)
        # Append QFT
        for op in qft(n).ops:
            c.ops.append(op)
        sv = c.run()
        actual = to_np(sv.state())
        expected_col = QFT[:, x]
        # Compare up to global phase: <expected | actual> should have |.|=1
        overlap = np.vdot(expected_col, actual)
        assert abs(abs(overlap) - 1.0) < 1e-5


# ---------- Grover's Algorithm ----------


def grover_oracle_marking_x(n: int, target: int) -> Circuit:
    """An oracle that flips the phase of basis state |target>.

    Implementation: surround target with X gates so that |target> -> |1...1>,
    then apply a multi-controlled Z (here we only support up to 2 qubits;
    for generality, we use a Z gate on the last qubit conditioned via
    repeated CNOTs onto an ancilla. To keep things simple we restrict to
    n <= 3 and decompose the multi-controlled Z explicitly.
    """
    if n == 1:
        c = Circuit(1)
        if target == 0:
            c.z(0)  # phase flip on |0>: Z|0> = |0>, that's wrong.
            # We want phase flip on |target> only. For n=1, target=0:
            # apply X Z X = -Z, which is a phase flip on |0>. Use that.
            c = Circuit(1)
            c.x(0).z(0).x(0)
        else:
            c.z(0)
        return c
    if n == 2:
        c = Circuit(2)
        # Wrap target with X's where bits are 0
        for q in range(2):
            if not ((target >> (n - 1 - q)) & 1):
                c.x(q)
        # Multi-controlled Z = CZ for 2 qubits
        c.cz(0, 1)
        for q in range(2):
            if not ((target >> (n - 1 - q)) & 1):
                c.x(q)
        return c
    if n == 3:
        # 3-qubit controlled-controlled-Z (CCZ).
        # Standard decomposition: 6 CNOTs + 7 T/Tdg + 1 H sandwich. But our
        # simulator natively supports CNOT, T, Tdg, H, so we can build it.
        c = Circuit(3)
        for q in range(3):
            if not ((target >> (n - 1 - q)) & 1):
                c.x(q)
        # CCZ on qubits 0,1,2 -- use the H,CCX,H trick: CCZ = H_2 CCX(0,1->2) H_2
        # Build CCX (Toffoli) from standard decomposition:
        # H 2; CNOT 1,2; Tdg 2; CNOT 0,2; T 2; CNOT 1,2; Tdg 2; CNOT 0,2;
        # T 1; T 2; H 2; CNOT 0,1; T 0; Tdg 1; CNOT 0,1
        # Then we apply H 2 again to convert CCX to CCZ.
        # Simpler: CCZ decomposition (no H sandwich):
        # CNOT 1,2; Tdg 2; CNOT 0,2; T 2; CNOT 1,2; Tdg 2; CNOT 0,2;
        # T 1; T 2; CNOT 0,1; T 0; Tdg 1; CNOT 0,1
        c.cnot(1, 2)
        c.tdg(2)
        c.cnot(0, 2)
        c.t(2)
        c.cnot(1, 2)
        c.tdg(2)
        c.cnot(0, 2)
        c.t(1); c.t(2)
        c.cnot(0, 1)
        c.t(0); c.tdg(1)
        c.cnot(0, 1)
        for q in range(3):
            if not ((target >> (n - 1 - q)) & 1):
                c.x(q)
        return c
    raise NotImplementedError("test only covers n in {1,2,3}")


def grover_diffusion(n: int) -> Circuit:
    """Diffusion (inversion about the mean) operator: H X CZ X H pattern."""
    c = Circuit(n)
    for q in range(n):
        c.h(q)
        c.x(q)
    # Multi-controlled Z on |1...1>
    if n == 1:
        c.z(0)
    elif n == 2:
        c.cz(0, 1)
    elif n == 3:
        # CCZ as above (target = 7 = |111>, no X wrapping needed)
        c.cnot(1, 2); c.tdg(2)
        c.cnot(0, 2); c.t(2)
        c.cnot(1, 2); c.tdg(2)
        c.cnot(0, 2); c.t(1); c.t(2)
        c.cnot(0, 1); c.t(0); c.tdg(1)
        c.cnot(0, 1)
    for q in range(n):
        c.x(q)
        c.h(q)
    return c


def grover_circuit(n: int, target: int, n_iters: int) -> Circuit:
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(n_iters):
        for op in grover_oracle_marking_x(n, target).ops:
            c.ops.append(op)
        for op in grover_diffusion(n).ops:
            c.ops.append(op)
    return c


@pytest.mark.parametrize("target", [0, 1, 2, 3])
def test_grover_n2_finds_target(target):
    """For n=2, one Grover iteration gives 100% probability of the marked state."""
    n = 2
    n_iters = 1  # exact for n=2 with single marked item
    sv = grover_circuit(n, target, n_iters).run()
    p = sv.probabilities()
    assert p[target] == pytest.approx(1.0, abs=1e-5), (
        f"target={target}, got probs={p}"
    )


@pytest.mark.parametrize("target", [0, 3, 5, 7])
def test_grover_n3_amplifies_target(target):
    """For n=3, two Grover iterations push the marked state probability above 90%."""
    n = 3
    n_iters = 2
    sv = grover_circuit(n, target, n_iters).run()
    p = sv.probabilities()
    assert p[target] > 0.9, f"target={target}, got probs={p}"
    # Sum must still be 1
    assert p.sum() == pytest.approx(1.0, abs=1e-5)


# ---------- Deutsch-Jozsa ----------


def test_deutsch_jozsa_constant_zero():
    """For f(x) = 0 (constant), DJ should output |0...0>."""
    n = 3  # n input qubits + 1 ancilla
    c = Circuit(n + 1)
    c.x(n)  # ancilla = |1>
    for q in range(n + 1):
        c.h(q)
    # Oracle for f=0: do nothing
    for q in range(n):
        c.h(q)
    sv = c.run()
    p = sv.probabilities()
    # Top n qubits should be |0...0>; ancilla can be anything but should be |->
    # Marginalize: probability that the first n qubits are all 0
    # Indexing: top n qubits = MSBs of the (n+1)-bit index.
    n_total = n + 1
    prob_top_zero = 0.0
    for idx in range(2**n_total):
        top = idx >> 1  # drop the LSB (ancilla)
        if top == 0:
            prob_top_zero += p[idx]
    assert prob_top_zero == pytest.approx(1.0, abs=1e-5)


def test_deutsch_jozsa_balanced_xor():
    """For f(x) = x_0 XOR x_1 XOR ... (balanced), DJ should NOT output |0...0>."""
    n = 3
    c = Circuit(n + 1)
    c.x(n)
    for q in range(n + 1):
        c.h(q)
    # Oracle: phase = (-1)^f(x) where f(x) = parity of x.
    # Implement as: for each input qubit q, CNOT(q, ancilla)
    for q in range(n):
        c.cnot(q, n)
    for q in range(n):
        c.h(q)
    sv = c.run()
    p = sv.probabilities()
    # Probability that the first n qubits are all 0:
    n_total = n + 1
    prob_top_zero = 0.0
    for idx in range(2**n_total):
        top = idx >> 1
        if top == 0:
            prob_top_zero += p[idx]
    # For balanced f, this should be exactly 0
    assert prob_top_zero == pytest.approx(0.0, abs=1e-5)
