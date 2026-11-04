import numpy as np
import pytest
from doublemdp.toys.core import Navigation, Bandit3D, covered_segments
from doublemdp.toys.datasets import navigation_data, bandit_data, rollout_controller


def test_union_collision_rejects_tunneling_with_valid_endpoints():
    boxes = np.array([[[0, 0], [.4, 1]], [[.6, 0], [1, 1]]])
    assert covered_segments([.2, .5], [.2, .5], boxes)
    assert covered_segments([.8, .5], [.8, .5], boxes)
    assert not covered_segments([.2, .5], [.8, .5], boxes)
    assert covered_segments([.2, .5], [.8, .5], np.r_[boxes, [[[.3, .4], [.7, .6]]]])


@pytest.mark.parametrize('dimension', [2, 3])
def test_ladder_requires_more_decisions_and_goal_direction_can_be_dead_end(dimension):
    lengths = []
    for stages in (2, 4):
        env = Navigation(dimension, stages)
        rows = rollout_controller(env, env.waypoints(), np.random.RandomState(4), noise=0)
        assert rows[-1]['rewards'] == 1
        assert not any(row['collision'] for row in rows)
        lengths.append(len(rows))
        position = env.dead_ends[0]
        forward = np.zeros(dimension); forward[0] = 1
        for _ in range(5): position, _, _, _, collision = env.transition(position, forward)
        assert collision
        assert np.linalg.norm(env.dead_ends[0]-env.goal) < np.linalg.norm(env.start-env.goal)
    assert lengths[1] > 1.8*lengths[0]


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('condition', ['stitching_supported', 'detour_supported_gap', 'disconnected_support_control'])
def test_fragment_controls_have_no_full_success_and_correct_connectivity(dimension, condition):
    arrays, metadata = navigation_data(dimension=dimension, trajectories=4, condition=condition, seed=91)
    audit = metadata['audit']
    assert audit['full_start_to_goal_episodes'] == 0
    assert audit['fragment_graph']['connected'] == (condition != 'disconnected_support_control')
    assert audit['all_saved_moves_collision_safe']
    assert np.all(arrays['masks'][arrays['terminated']] == 0)
    assert np.all(arrays['masks'][arrays['truncated']] == 1)
    env = Navigation(dimension)
    _, sparse, dense, done, _ = env.transition(env.physical(arrays['observations']), arrays['actions'])
    np.testing.assert_allclose(arrays['rewards'], sparse, atol=1e-6)
    np.testing.assert_allclose(arrays['rewards_dense'], dense, atol=2e-6)


def test_bandit_is_three_dimensional_and_best_mode_rare_in_every_context():
    actions, metadata = bandit_data(6000, 12)
    env = Bandit3D()
    assert actions['actions'].shape == (6000, 3)
    for context in range(env.contexts):
        best = (7+context) % 8
        assert env.weights(context)[best] == pytest.approx(.015)
        assert np.argmax(env.reward(env.centers, context)) == best
        assert env.density(env.centers[best], context) > 0
        gap = Bandit3D(gap=True)
        assert gap.density(gap.centers[best], context) == 0
        assert gap.support_distance(gap.centers[best], context) > .5
    assert np.all(env.density(actions['actions'], actions['context']) > 0)
    assert np.all(actions['masks'] == 0)


def test_endpoint_kl_reference_is_objective_specific_and_respects_true_gap():
    from doublemdp.toys.analysis import bandit_reference
    from doublemdp.toys.core import Bandit3D
    for gap in (False,True):
        task=Bandit3D(gap=gap);reference=bandit_reference(task,eta=1e7,radial_points=128)
        for row in reference['contexts']:
            np.testing.assert_allclose(row['mode_mass'],task.weights(row['context']),atol=1e-7)
            if gap:assert row['mode_mass'][(7+row['context'])%8]==0
