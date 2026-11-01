"""Physical continuation validity, reward timing and censoring safeguards."""
import numpy as np
import pytest
from doublemdp.toys.core import Navigation
from doublemdp.visualization.inner import continuation,probe_states


def test_censored_no_motion_is_an_interval_not_a_zero_value_claim():
    env,_,positions=probe_states('complex_maze2d',{})
    info,tape=continuation(env,positions,lambda obs,seed:np.zeros_like(obs),particles=3,horizon=7)
    np.testing.assert_array_equal(info['mean'],0)
    np.testing.assert_allclose(info['upper_bound_mean'],env.gamma**7)
    assert info['actual_transitions']==3*3*7 and info['policy_state_samples']==3*3*7
    assert all(info['censored_fraction'])
    assert tape['positions'].shape==(8,3,3,2)
    np.testing.assert_array_equal(tape['lengths'],7)


def test_success_reward_is_first_transition_then_terminal_absorbing():
    env=Navigation(2,3)
    def policy(obs,seed):return np.broadcast_to([1.,0.],obs.shape)
    info,tape=continuation(env,np.array([[8.76,0.]]),policy,particles=2,horizon=8)
    np.testing.assert_array_equal(info['mean'],1)
    np.testing.assert_array_equal(info['tail_upper_bound_mean'],0)
    np.testing.assert_array_equal(tape['lengths'],1)
    assert info['actual_transitions']==2 and info['vector_steps']==1
    assert tape['valid_transitions'].sum()==2


def test_invalid_and_terminal_initial_states_are_rejected():
    env=Navigation(2,3);policy=lambda obs,seed:np.zeros_like(obs)
    with pytest.raises(ValueError,match='Invalid'):continuation(env,np.array([[1.5,.4]]),policy)
    with pytest.raises(ValueError,match='Terminal'):continuation(env,env.goal[None],policy)
    for task in ['complex_maze2d','navigation3d']:
        e,obs,pos=probe_states(task,{})
        assert len(obs)==3 and np.all(e.valid(pos))
