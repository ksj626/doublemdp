"""Compatibility entry point; implementation: doublemdp.agents.diffusion.bdpo.probe_history."""
import importlib
import sys

_impl = importlib.import_module('doublemdp.agents.diffusion.bdpo.probe_history')
if __name__ == "__main__":
    raise SystemExit(_impl.main())
else:
    globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
    sys.modules[__name__] = _impl
