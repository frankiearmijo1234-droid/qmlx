"""State-vector quantum simulator.

The state is stored as a complex tensor of shape (2,)*n_qubits. A single-qubit
gate is applied by contracting the 2x2 gate matrix with the qubit's axis using
einsum / tensordot. A two-qubit gate is applied as a 4x4 matrix reshaped to
(2,2,2,2) and contracted with the two relevant axes.

Qubit indexing convention:
- Qubits are indexed 0..n-1.
- Qubit 0 is the LEFTMOST qubit in basis-state notation, i.e. state |q0 q1 ... q_{n-1}>.
- The state tensor has axis i corresponding to qubit i.
- When reshaped to a 1-D vector of length 2**n, the index is the integer
  formed by interpreting (q0, q1, ..., q_{n-1}) as a binary number with q0
  as the most significant bit. This matches Qiskit's "big-endian print order"
  for readability but is the standard convention used in textbooks.

This simulator scales as O(n * 2^n) time per single-qubit gate (and similarly
for two-qubit gates), and uses 2^n complex numbers of memory (~16 bytes each
in complex64). 25 qubits ~ 0.5 GB, 28 qubits ~ 4 GB, 30 qubits ~ 16 GB.
"""

from __future__ import annotations

from typing import Sequence
from . import backend as _b
from . import gates as _g


class StateVector:
    """A pure-state quantum register of `n_qubits` qubits.

    Initialized to |0...0>.
    """

    def __init__(self, n_qubits: int):
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if n_qubits > 30:
            raise ValueError(
                f"n_qubits={n_qubits} would require > 16 GB of memory; "
                "qmlx caps at 30 to prevent thrashing. "
                "Edit the source if you really mean to."
            )
        self.n = n_qubits
        # Allocate state, set |0...0> = 1
        xp = _b.xp()
        flat = _b.zeros((2**n_qubits,))
        # Set element 0 to 1.0+0j. Backend-agnostic way:
        if _b.name() == "mlx":
            # mlx supports item assignment via .at, but simplest is rebuild:
            data = [0.0] * (2**n_qubits)
            data[0] = 1.0
            flat = _b.array(data)
        else:
            flat[0] = 1.0
        self._state = flat.reshape((2,) * n_qubits)

    # ----- internal helpers -----

    def _apply_1q(self, U, qubit: int):
        """Apply a 2x2 gate to a single qubit by tensordot on its axis."""
        if not (0 <= qubit < self.n):
            raise IndexError(f"qubit index {qubit} out of range [0, {self.n})")
        xp = _b.xp()
        # tensordot(U, state, axes=([1],[qubit])) contracts U's column index
        # with the qubit axis, producing a tensor where the new axis is at
        # position 0. We then move it back to the qubit's position.
        new_state = xp.tensordot(U, self._state, axes=([1], [qubit]))
        new_state = xp.moveaxis(new_state, 0, qubit)
        self._state = new_state

    def _apply_2q(self, U4, q1: int, q2: int):
        """Apply a 4x4 gate to two distinct qubits.

        U4 is given in the basis ordering |q1 q2> = |00>,|01>,|10>,|11>.
        """
        if q1 == q2:
            raise ValueError("two-qubit gate requires distinct qubits")
        if not (0 <= q1 < self.n and 0 <= q2 < self.n):
            raise IndexError("qubit index out of range")
        xp = _b.xp()
        # Reshape 4x4 -> (2,2,2,2) with axes [out_q1, out_q2, in_q1, in_q2]
        U_t = U4.reshape((2, 2, 2, 2))
        # Contract in_q1 (axis 2) with self._state axis q1,
        # contract in_q2 (axis 3) with self._state axis q2.
        new_state = xp.tensordot(U_t, self._state, axes=([2, 3], [q1, q2]))
        # Resulting axes: [out_q1, out_q2, ...other state axes in original order
        # but with q1, q2 removed]. We need to put out_q1 at position q1 and
        # out_q2 at position q2.
        # After tensordot, axis 0 = out_q1, axis 1 = out_q2, then the remaining
        # state axes in their original relative order skipping q1 and q2.
        # Build a permutation that places everything correctly.
        n = self.n
        remaining = [i for i in range(n) if i != q1 and i != q2]
        # current axis layout: [out_q1, out_q2, *remaining]
        # target axis i should be:
        #   out_q1 if i == q1
        #   out_q2 if i == q2
        #   remaining[k] for i appearing as the k-th element of remaining
        current_to_target = {}
        current_to_target[0] = q1
        current_to_target[1] = q2
        for k, axis in enumerate(remaining):
            current_to_target[2 + k] = axis
        # Build permutation: target axis -> current axis
        target_to_current = [0] * n
        for cur, tgt in current_to_target.items():
            target_to_current[tgt] = cur
        new_state = xp.transpose(new_state, target_to_current)
        self._state = new_state

    # ----- public single-qubit gates -----

    def x(self, q: int): self._apply_1q(_g.X(), q); return self
    def y(self, q: int): self._apply_1q(_g.Y(), q); return self
    def z(self, q: int): self._apply_1q(_g.Z(), q); return self
    def h(self, q: int): self._apply_1q(_g.H(), q); return self
    def s(self, q: int): self._apply_1q(_g.S(), q); return self
    def sdg(self, q: int): self._apply_1q(_g.Sdg(), q); return self
    def t(self, q: int): self._apply_1q(_g.T(), q); return self
    def tdg(self, q: int): self._apply_1q(_g.Tdg(), q); return self
    def rx(self, theta: float, q: int): self._apply_1q(_g.RX(theta), q); return self
    def ry(self, theta: float, q: int): self._apply_1q(_g.RY(theta), q); return self
    def rz(self, theta: float, q: int): self._apply_1q(_g.RZ(theta), q); return self
    def phase(self, phi: float, q: int): self._apply_1q(_g.Phase(phi), q); return self

    # ----- public two-qubit gates -----

    def cnot(self, control: int, target: int):
        self._apply_2q(_g.CNOT(), control, target); return self

    cx = cnot

    def cz(self, q1: int, q2: int):
        self._apply_2q(_g.CZ(), q1, q2); return self

    def swap(self, q1: int, q2: int):
        self._apply_2q(_g.SWAP(), q1, q2); return self

    def apply_unitary(self, U, qubits: Sequence[int]):
        """Apply an arbitrary unitary to a set of qubits.

        U must be a (2^k, 2^k) matrix where k = len(qubits). Currently
        supports k=1 and k=2.
        """
        k = len(qubits)
        if k == 1:
            self._apply_1q(U, qubits[0])
        elif k == 2:
            self._apply_2q(U, qubits[0], qubits[1])
        else:
            raise NotImplementedError(
                f"apply_unitary on {k} qubits not yet supported (max 2)"
            )
        return self

    # ----- inspection -----

    def state(self):
        """Return the state as a flat (2**n,) backend array."""
        return self._state.reshape((2**self.n,))

    def state_numpy(self):
        """Return the state as a flat (2**n,) NumPy array."""
        return _b.to_numpy(self._state.reshape((2**self.n,)))

    def probabilities(self):
        """Probabilities |amplitude|^2 for each basis state, as a NumPy array."""
        import numpy as np
        s = self.state_numpy()
        return np.abs(s) ** 2

    def sample(self, n_shots: int = 1, seed: int | None = None):
        """Sample basis-state outcomes from the state vector.

        Returns a NumPy array of integer outcomes in [0, 2**n).
        """
        import numpy as np
        rng = np.random.default_rng(seed)
        probs = self.probabilities()
        # Numerical safety: clip negatives from rounding, renormalize.
        probs = np.clip(probs, 0.0, None)
        probs = probs / probs.sum()
        return rng.choice(len(probs), size=n_shots, p=probs)

    def expectation_z(self, qubit: int) -> float:
        """<Z_qubit> expectation value: P(qubit=0) - P(qubit=1)."""
        import numpy as np
        probs = self.probabilities()
        n = self.n
        # The flat index i corresponds to bits (b_0, b_1, ..., b_{n-1}) where
        # b_0 is the most significant. Bit value of `qubit` in index i is:
        #   (i >> (n - 1 - qubit)) & 1
        idx = np.arange(len(probs))
        bit = (idx >> (n - 1 - qubit)) & 1
        return float(np.sum(probs * (1 - 2 * bit)))

    def __repr__(self):
        return f"StateVector(n_qubits={self.n}, backend={_b.name()})"
