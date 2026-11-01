"""Native image augmentation output and complete dataset RNG draw parity."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from doublemdp.agents.flow.augmentation import augment_images
ROOT=Path(__file__).resolve().parents[1]


def upstream():
    p=ROOT/'third_party/fql/utils/datasets.py'
    spec=importlib.util.spec_from_file_location('fql_source_augmentation',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def same_rng(a,b):
    assert a[0]==b[0] and a[2:]==b[2:];np.testing.assert_array_equal(a[1],b[1])


@pytest.mark.parametrize('probability',[None,0.,.5,1.])
def test_native_gate_offsets_paired_crops_and_subsequent_rng_are_identical(probability):
    r=np.random.RandomState(11);n=9
    arrays=dict(observations=r.randint(0,256,(n,7,6,9),dtype=np.uint8),next_observations=r.randint(0,256,(n,7,6,9),dtype=np.uint8),actions=r.normal(size=(n,2)),terminals=np.r_[np.zeros(n-1),1.])
    native=upstream().Dataset.create(freeze=False,**arrays);native.p_aug=probability
    ours=np.random.RandomState(91);saved=np.random.get_state();np.random.seed(91)
    try:
        for _ in range(12):
            expected=native.sample(4)
            indices=ours.randint(n,size=4);batch={k:v[indices] for k,v in arrays.items()}
            actual=augment_images(batch,ours,probability)
            for key in expected:np.testing.assert_array_equal(actual[key],expected[key])
            same_rng(ours.get_state(),np.random.get_state())
    finally:np.random.set_state(saved)


def test_pixel_dictionary_keeps_proprioception_and_matches_raw_crop_with_exact_resume():
    random=np.random.RandomState(3);a=random.randint(0,256,(4,9,7,3),dtype=np.uint8);b=255-a;state=random.normal(size=(4,5))
    raw=dict(observations=a,next_observations=b,actions=np.zeros((4,2)))
    wrapped=dict(observations={'pixels':a,'state':state},next_observations={'pixels':b,'state':state+1},actions=np.zeros((4,2)))
    left=np.random.RandomState(22);right=np.random.RandomState(22)
    raw_out=augment_images(raw,left,1.);dict_out=augment_images(wrapped,right,1.)
    np.testing.assert_array_equal(raw_out['observations'],dict_out['observations']['pixels'])
    np.testing.assert_array_equal(raw_out['next_observations'],dict_out['next_observations']['pixels'])
    np.testing.assert_array_equal(state,dict_out['observations']['state'])
    saved=right.get_state();expected=augment_images(wrapped,right,.5)
    restored=np.random.RandomState();restored.set_state(saved);actual=augment_images(wrapped,restored,.5)
    for key in ('observations','next_observations'):
        for field in ('pixels','state'):np.testing.assert_array_equal(actual[key][field],expected[key][field])
    np.testing.assert_array_equal(a,raw['observations'])
