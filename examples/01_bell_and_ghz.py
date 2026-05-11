"""Bell state and GHZ state -- the "hello world" of quantum computing.

Run:
    python examples/01_bell_and_ghz.py
"""

from qmlx import Circuit


def bell():
    """Create a Bell state: (|00> + |11>) / sqrt(2)."""
    c = Circuit(2)
    c.h(0)        # put qubit 0 into superposition
    c.cnot(0, 1)  # entangle qubit 0 with qubit 1
    sv = c.run()
    print("Bell state probabilities:")
    for i, p in enumerate(sv.probabilities()):
        print(f"  |{i:02b}>: {p:.4f}")


def ghz(n: int = 4):
    """Create an n-qubit GHZ state: (|0...0> + |1...1>) / sqrt(2)."""
    c = Circuit(n).h(0)
    for q in range(n - 1):
        c.cnot(q, q + 1)
    sv = c.run()
    print(f"\n{n}-qubit GHZ state probabilities (showing nonzero only):")
    for i, p in enumerate(sv.probabilities()):
        if p > 1e-6:
            bits = format(i, f"0{n}b")
            print(f"  |{bits}>: {p:.4f}")


if __name__ == "__main__":
    bell()
    ghz(4)
