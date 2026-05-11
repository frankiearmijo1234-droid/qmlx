"""Grover's algorithm: search an unstructured database in O(sqrt(N)) time.

Here we mark a single basis state and watch the probability concentrate
on it after a few iterations.

Run:
    python examples/02_grover.py
"""

import math
from qmlx import Circuit


def grover_3q(target: int, n_iters: int):
    """3-qubit Grover with the given marked state."""
    c = Circuit(3)

    # 1. Initialize uniform superposition
    for q in range(3):
        c.h(q)

    for _ in range(n_iters):
        # 2. Oracle: flip phase of |target>
        # Wrap in X's so |target> becomes |111>, apply CCZ, unwrap
        for q in range(3):
            if not ((target >> (2 - q)) & 1):
                c.x(q)
        # CCZ decomposition (no H sandwich) on qubits 0,1,2
        c.cnot(1, 2); c.tdg(2); c.cnot(0, 2); c.t(2)
        c.cnot(1, 2); c.tdg(2); c.cnot(0, 2); c.t(1); c.t(2)
        c.cnot(0, 1); c.t(0); c.tdg(1); c.cnot(0, 1)
        for q in range(3):
            if not ((target >> (2 - q)) & 1):
                c.x(q)

        # 3. Diffusion: H X CCZ X H pattern
        for q in range(3):
            c.h(q); c.x(q)
        c.cnot(1, 2); c.tdg(2); c.cnot(0, 2); c.t(2)
        c.cnot(1, 2); c.tdg(2); c.cnot(0, 2); c.t(1); c.t(2)
        c.cnot(0, 1); c.t(0); c.tdg(1); c.cnot(0, 1)
        for q in range(3):
            c.x(q); c.h(q)

    return c.run()


def main():
    target = 5  # |101>
    N = 8
    optimal = round(math.pi / 4 * math.sqrt(N))
    print(f"Searching for |{target:03b}> among {N} states.")
    print(f"Optimal iterations ~= (pi/4) sqrt(N) = {optimal}\n")

    print(f"{'iters':>5}  {'P(target)':>10}")
    print("-" * 22)
    for n_iters in range(0, 4):
        sv = grover_3q(target, n_iters)
        p = sv.probabilities()
        print(f"{n_iters:>5}  {p[target]:>10.4f}")


if __name__ == "__main__":
    main()
