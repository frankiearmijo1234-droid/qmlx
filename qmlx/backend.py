"""Backend selection for qmlx.

Tries to use MLX (Apple Silicon GPU via Metal) and falls back to NumPy.
Both backends present a near-identical array API, so the simulator code
is written once and runs on whichever backend is available.

You can force a backend with the QMLX_BACKEND environment variable:
    QMLX_BACKEND=numpy python script.py
    QMLX_BACKEND=mlx    python script.py
"""

from __future__ import annotations

import os
import warnings
from typing import Any

_BACKEND_NAME: str
_xp: Any  # the active array module (mlx.core or numpy)
_complex_dtype: Any


def _try_import_mlx():
    try:
        import mlx.core as mx  # type: ignore
        return mx
    except ImportError:
        return None


_forced = os.environ.get("QMLX_BACKEND", "").lower().strip()

if _forced == "numpy":
    import numpy as _np
    _xp = _np
    _BACKEND_NAME = "numpy"
    _complex_dtype = _np.complex64
elif _forced == "mlx":
    _mx = _try_import_mlx()
    if _mx is None:
        raise ImportError(
            "QMLX_BACKEND=mlx was requested but mlx is not installed. "
            "Install with: pip install mlx (Apple Silicon only)."
        )
    _xp = _mx
    _BACKEND_NAME = "mlx"
    _complex_dtype = _mx.complex64
else:
    # Auto-detect: prefer MLX, fall back to NumPy.
    _mx = _try_import_mlx()
    if _mx is not None:
        _xp = _mx
        _BACKEND_NAME = "mlx"
        _complex_dtype = _mx.complex64
    else:
        import numpy as _np
        _xp = _np
        _BACKEND_NAME = "numpy"
        _complex_dtype = _np.complex64
        warnings.warn(
            "qmlx: MLX not available, using NumPy backend. "
            "Install MLX on Apple Silicon for GPU acceleration: pip install mlx",
            stacklevel=2,
        )


def name() -> str:
    """Name of the active backend ('mlx' or 'numpy')."""
    return _BACKEND_NAME


def xp():
    """Return the active array module."""
    return _xp


def complex_dtype():
    """The complex dtype used for state vectors."""
    return _complex_dtype


def array(data, dtype=None):
    """Create an array on the active backend."""
    if dtype is None:
        dtype = _complex_dtype
    return _xp.array(data, dtype=dtype)


def zeros(shape, dtype=None):
    if dtype is None:
        dtype = _complex_dtype
    return _xp.zeros(shape, dtype=dtype)


def to_numpy(arr):
    """Convert a backend array to a NumPy array.

    For MLX, this materializes the lazy computation and copies to a NumPy
    array. For NumPy, this is a no-op.
    """
    if _BACKEND_NAME == "mlx":
        import numpy as _np
        # mlx arrays implement __array__ protocol; np.array(...) works.
        return _np.array(arr)
    return arr


def materialize(arr):
    """Force evaluation of a (possibly lazy) MLX array. No-op for NumPy."""
    if _BACKEND_NAME == "mlx":
        # mx.eval forces lazy graph evaluation
        _xp.eval(arr)
    return arr
