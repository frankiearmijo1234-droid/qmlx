"""Quantum Fourier Transform: the building block of Shor's algorithm,
phase estimation, and many other quantum algorithms.

Run:
    python examples/03_qft.py
"""

import math
import numpy as np
from qmlx import Circuit, backend


def qft(n: int) -> Circuit:
    """Standard QFT with bit-reversal swaps at the end."""
    c = Circuit(n)
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            theta = math.pi / (2 ** (k - j))
            # Controlled-Phase decomposition
            c.phase(theta / 2, k)
            c.cnot(k, j)
            c.phase(-theta / 2, j)
            c.cnot(k, j)
            c.phase(theta / 2, j)
    for i in range(n // 2):
        c.swap(i, n - 1 - i)
    return c


def main():
    n = 4
    print(f"Applying QFT to |0...0> on {n} qubits.\n")

    sv = qft(n).run()
    p = sv.probabilities()
    print("Output probabilities (should be uniform 1/16 = 0.0625):")
    for i, prob in enumerate(p):
        bar = "#" * int(prob * 200)
        print(f"  |{i:0{n}b}>: {prob:.4f} {bar}")

    print(f"\nMax deviation from uniform: {abs(p - 1/2**n).max():.2e}")


if __name__ == "__main__":
    main()
