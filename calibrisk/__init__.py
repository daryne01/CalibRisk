"""CalibRisk research engine.

Recommendations produced by this package are for human review only. Nothing here acts on
live equipment, and nothing here establishes metrological traceability or ISO/IEC 17025
conformity.
"""

import os as _os

# Avoid a spurious joblib/loky warning on Windows when sklearn queries physical cores.
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(_os.cpu_count() or 1))
import warnings as _warnings

_warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

try:  # loky shells out to wmic (absent on recent Windows) to count physical cores; pre-fill its cache
    from joblib.externals.loky.backend import context as _loky_ctx

    if _loky_ctx.physical_cores_cache is None:
        _loky_ctx.physical_cores_cache = _os.cpu_count() or 1
except Exception:  # noqa: BLE001
    pass

__version__ = "0.1.1"
