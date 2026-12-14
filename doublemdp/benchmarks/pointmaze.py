"""Read-only pointmaze geometry for spatial policy/value diagnostics."""
from __future__ import annotations

from copy import deepcopy
import numpy as np


def pointmaze_snapshot(env):
    """Copy map and goal metadata after reset, without stepping or consuming RNG.

    Coordinates are physical world coordinates: map cell ``(i,j)`` is centered
    at ``(j,i) * maze_unit - offset_xy``. The policy's frame-stacked goal is
    copied separately from the physical goal. Native 1.1 environments retrieve
    the same snapshot from their isolated simulator process.
    """
    from .bridge import ProcessEnv
    if isinstance(env, ProcessEnv):
        return env.pointmaze_snapshot()

    base = env.unwrapped
    observation = np.asarray(base.get_ob())
    if observation.shape != (2,) or tuple(base.action_space.shape) != (2,):
        raise ValueError('Pointmaze heatmaps require two-dimensional state and action observations')
    if getattr(base, 'cur_task_info', None) is None:
        raise RuntimeError('Reset the pointmaze evaluation environment before taking its snapshot')
    # Inspect actual wrappers, without delegated attribute lookup or mutation.
    wrapper, node, seen = None, env, set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        fields = vars(node)
        if 'spec' in fields and isinstance(fields['spec'], dict) and 'frame_stack' in fields:
            wrapper = node
            break
        node = fields.get('env')
    protocol = wrapper.spec['protocol'] if wrapper is not None else 'reward_single_task'
    goal = np.asarray(base.cur_goal_xy, dtype=np.float32).copy()
    return dict(
        maze_map=np.asarray(base.maze_map, dtype=np.int8).copy(),
        maze_unit=float(base._maze_unit),
        offset_xy=np.array([base._offset_x, base._offset_y], dtype=np.float32),
        maze_type=base._maze_type,
        goal_xy=goal,
        goal_observation=np.asarray(wrapper.goal if wrapper is not None else goal, dtype=np.float32).copy(),
        goal_conditioned=protocol.startswith('goal_conditioned'),
        oracle_goal=bool(base._use_oracle_rep),
        frame_stack=int(wrapper.frame_stack) if wrapper is not None else 1,
        position=observation.astype(np.float32, copy=True),
        point_radius=float(base.model.geom('pointbody').size[0]),
        goal_radius=float(base._goal_tol),
        task_id=base.cur_task_id,
        teleports=deepcopy(base._teleport_info),
    )
