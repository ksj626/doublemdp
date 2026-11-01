"""Extracted DAC e254357 (GPL-3.0); see docs/sources_simple_diffusion.md."""

import flax
import collections
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

Batch = collections.namedtuple(
    'Batch',
    ['observations', 'actions', 'rewards', 'masks', 'next_observations'])

PRNGKey = Any
Params = flax.core.FrozenDict[str, Any]
Shape = Sequence[int]
InfoDict = Dict[str, Any]

