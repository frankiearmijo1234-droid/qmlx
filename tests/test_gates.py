"""Tests for the gate matrices themselves: unitarity, known identities."""

import math
import numpy as np
import pytest

from qmlx import gates, backend


def to_np(arr):
    return backend.to_numpy(arr)


@pytest.mark.parametrize("gate_fn", [gates.I, gates.X, gates.Y, gates.Z, gates.H,
                                       gates.S, gates.Sdg, gates.T, gates.Tdg])
def test_single_qubit_unitarity(gate_fn):
    U = to_np(gate_fn())
    assert U.shape == (2, 2)
    # U U^dagger = I
    prod = U @ U.conj().T
    np.testing.assert_allclose(prod, np.eye(2), atol=1e-6)


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.234, math.pi, 2 * math.pi])
@pytest.mark.parametrize("rot_fn", [gates.RX, gates.RY, gates.RZ])
def test_rotation_unitarity(rot_fn, theta):
    U = to_np(rot_fn(theta))
    prod = U @ U.conj().T
    np.testing.assert_allclose(prod, np.eye(2), atol=1e-6)


def test_pauli_squared_is_identity():
    """X^2 = Y^2 = Z^2 = I."""
    for P in [gates.X, gates.Y, gates.Z]:
        M = to_np(P())
        np.testing.assert_allclose(M @ M, np.eye(2), atol=1e-6)


def test_hadamard_squared_is_identity():
    H = to_np(gates.H())
    np.testing.assert_allclose(H @ H, np.eye(2), atol=1e-6)


def test_S_squared_is_Z():
    S = to_np(gates.S())
    Z = to_np(gates.Z())
    np.testing.assert_allclose(S @ S, Z, atol=1e-6)


def test_T_fourth_is_Z():
    T = to_np(gates.T())
    Z = to_np(gates.Z())
    T4 = T @ T @ T @ T
    np.testing.assert_allclose(T4, Z, atol=1e-6)


def test_S_Sdg_is_identity():
    S = to_np(gates.S())
    Sdg = to_np(gates.Sdg())
    np.testing.assert_allclose(S @ Sdg, np.eye(2), atol=1e-6)


def test_T_Tdg_is_identity():
    T = to_np(gates.T())
    Tdg = to_np(gates.Tdg())
    np.testing.assert_allclose(T @ Tdg, np.eye(2), atol=1e-6)


def test_pauli_anticommutation():
    """{X, Y} = 0, {Y, Z} = 0, {X, Z} = 0."""
    X = to_np(gates.X())
    Y = to_np(gates.Y())
    Z = to_np(gates.Z())
    np.testing.assert_allclose(X @ Y + Y @ X, np.zeros((2, 2)), atol=1e-6)
    np.testing.assert_allclose(Y @ Z + Z @ Y, np.zeros((2, 2)), atol=1e-6)
    np.testing.assert_allclose(X @ Z + Z @ X, np.zeros((2, 2)), atol=1e-6)


def test_pauli_commutator_XY_eq_2iZ():
    """[X, Y] = 2i Z."""
    X = to_np(gates.X())
    Y = to_np(gates.Y())
    Z = to_np(gates.Z())
    np.testing.assert_allclose(X @ Y - Y @ X, 2j * Z, atol=1e-6)


def test_RX_at_pi_is_iX():
    """RX(pi) = -i X."""
    U = to_np(gates.RX(math.pi))
    X = to_np(gates.X())
    np.testing.assert_allclose(U, -1j * X, atol=1e-6)


def test_RZ_at_pi_is_iZ():
    """RZ(pi) = -i Z."""
    U = to_np(gates.RZ(math.pi))
    Z = to_np(gates.Z())
    np.testing.assert_allclose(U, -1j * Z, atol=1e-6)


def test_two_qubit_unitarity():
    for fn in [gates.CNOT, gates.CZ, gates.SWAP]:
        U = to_np(fn())
        assert U.shape == (4, 4)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-6)


def test_CNOT_squared_is_identity():
    cnot = to_np(gates.CNOT())
    np.testing.assert_allclose(cnot @ cnot, np.eye(4), atol=1e-6)


def test_SWAP_squared_is_identity():
    swap = to_np(gates.SWAP())
    np.testing.assert_allclose(swap @ swap, np.eye(4), atol=1e-6)
