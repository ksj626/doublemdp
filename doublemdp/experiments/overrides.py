"""Typed dotted overrides and Cartesian sweep axes (no shell evaluation)."""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
import re


# Explicitly scoped axes; other grid keys keep their common sweep semantics.
GRID_METHODS = {'agent.bootstrap_chain': frozenset({'fin'})}


def assignment(text):
    key, separator, raw = text.partition('=')
    if not separator or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', key):
        raise ValueError(f'Expected dotted.key=VALUE, got {text!r}')
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        if not raw or raw[0] in '[{"' or raw in ('True', 'False', 'None'):
            raise ValueError(f'Invalid JSON value in {text!r}; use true, false, null, or quoted strings')
        value = raw
    return key, value


def put(config, key, value, *, allow_new=False):
    node = config
    parts = key.split('.')
    for part in parts[:-1]:
        if part not in node and allow_new:
            node[part] = {}
        if not isinstance(node.get(part), dict):
            raise ValueError(f'Unknown configuration path: {key}')
        node = node[part]
    leaf = parts[-1]
    if leaf not in node and not allow_new:
        raise ValueError(f'Unknown configuration key: {key}. Inspect `doublemdp config`; '
                         'use --allow-new-keys for an intentional extension.')
    node[leaf] = deepcopy(value)


def combinations(axes, *, method=None):
    parsed = [assignment(item) for item in axes]
    if len({key for key, _ in parsed}) != len(parsed):
        raise ValueError('A grid key may only appear once')
    for key, values in parsed:
        if not isinstance(values, list) or not values:
            raise ValueError(f'Grid {key} needs a nonempty JSON list')
    if method is not None:
        parsed = [(key, values) for key, values in parsed
                  if key not in GRID_METHODS or method in GRID_METHODS[key]]
    return [dict(zip((key for key, _ in parsed), values))
            for values in itertools.product(*(values for _, values in parsed))]
