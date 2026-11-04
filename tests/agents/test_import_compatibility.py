"""Historical pickle globals resolve to the canonical relocated classes."""
import importlib
import pickle

import pytest


@pytest.mark.parametrize('old,new,symbol', [
    ('doublemdp.agents.rql', 'doublemdp.agents.flow.rql.agent', 'RQLAgent'),
    ('doublemdp.agents.bdpo', 'doublemdp.agents.diffusion.bdpo.agent', 'BDPOAgent'),
    ('doublemdp.agents.simple.bc', 'doublemdp.agents.simple.bc.agent', 'BCAgent'),
    ('doublemdp.agents.flow.fql_native', 'doublemdp.agents.flow.fql.native', 'FQLAgent'),
])
def test_old_pickle_global_and_import_identity(old, new, symbol):
    expected = getattr(importlib.import_module(new), symbol)
    assert getattr(importlib.import_module(old), symbol) is expected
    assert pickle.loads(f'c{old}\n{symbol}\n.'.encode()) is expected
