"""Compatibility entry point; implementation: doublemdp.experiments.presets.fast."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
import sys

_impl = importlib.import_module('doublemdp.experiments.presets.fast')
if __name__ == "__main__":
    raise SystemExit(_impl.main())
else:
    globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
    sys.modules[__name__] = _impl
