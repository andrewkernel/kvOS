"""Run the unmodified kv-cache-bench harness with KVOptPrefix wired in for vault-* arms."""

import sys
from pathlib import Path

# Ensure local .pydeps (psutil) and this directory are on sys.path
_HERE = Path(__file__).resolve().parent
_PYDEPS = _HERE.parent / ".pydeps"
if _PYDEPS.is_dir() and str(_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_PYDEPS))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import benchmark  # noqa: E402
from kvopt_adapter import KVOptPrefix  # noqa: E402

# Wire KVOptPrefix into the unmodified benchmark harness
benchmark.VaultPrefix = KVOptPrefix

if __name__ == "__main__":
    benchmark.main()
