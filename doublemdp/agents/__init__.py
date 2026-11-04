"""Algorithms grouped by family; imports stay backend-lazy.

The extra search directory contains only aliases for pre-refactor checkpoint
module names. New code must import from simple, diffusion, flow, or common.
"""
from pathlib import Path

__path__.append(str(Path(__file__).with_name("_compat")))
