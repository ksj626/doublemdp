"""Historical module alias for saved checkpoints."""
import importlib
import sys
_impl = importlib.import_module('doublemdp.agents.diffusion.diffusion_ql.core.ql_diffusion')
globals().update({k:v for k,v in vars(_impl).items() if not k.startswith("__")})
sys.modules[__name__] = _impl
