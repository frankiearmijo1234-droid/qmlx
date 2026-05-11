"""qmlx: A quantum state-vector simulator for Apple Silicon (MLX) with NumPy fallback.

Quick start:

    from qmlx import Circuit

    # Bell state
    c = Circuit(2)
    c.h(0).cnot(0, 1)
    sv = c.run()
    print(sv.probabilities())     # [0.5, 0, 0, 0.5]
    print(sv.sample(1000, seed=0))  # ~equal mix of 0 and 3
"""

from .simulator import StateVector
from .circuit import Circuit, Op
from . import gates
from . import backend

__version__ = "0.1.0"

__all__ = ["StateVector", "Circuit", "Op", "gates", "backend", "__version__"]
