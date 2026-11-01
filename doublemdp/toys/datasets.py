"""Independent fixed-data generators and explicit continuous-support audits."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .core import Navigation, Bandit3D, covered_segments
from ..data import save_dataset

CONDITIONS = ("mixed_quality", "stitching_supported", "detour_supported_gap", "disconnected_support_control")


def bandit_data(count=50000, seed=2026, gap=False):
    task = Bandit3D(gap=gap); rng = np.random.RandomState(seed)
    contexts = np.arange(count) % task.contexts; rng.shuffle(contexts)
    modes = np.asarray([rng.choice(8, p=task.weights(c)) for c in contexts])
    direction = rng.normal(size=(count, 3)); direction /= np.linalg.norm(direction, axis=1)[:, None]
    actions = task.centers[modes]+direction*(task.radius*rng.uniform(size=count)**(1/3))[:, None]
    observations = np.eye(task.contexts, dtype=np.float32)[contexts]
    arrays = dict(observations=observations, next_observations=observations.copy(), actions=actions.astype(np.float32),
                  rewards=task.reward(actions, contexts).astype(np.float32), masks=np.zeros(count, np.float32),
                  terminals=np.ones(count, np.float32), terminated=np.ones(count, bool), truncated=np.zeros(count, bool),
                  episode_id=np.arange(count), context=contexts, mode=modes)
    metadata = {"kind": "bandit3d", "version": "balls-v1", "terminal_bandit": True, "dataset_seed": seed,
                "gap": gap, "behavior": "context-rotated mixture of eight uniform finite-support balls",
                "centers": task.centers.tolist(), "radius": task.radius,
                "context_weights": [task.weights(c).tolist() for c in range(task.contexts)],
                "high_mode": [(7+c) % 8 for c in range(task.contexts)],
                "behavior_reward_by_context": [float(arrays['rewards'][contexts == c].mean()) for c in range(task.contexts)],
                "oracle_access": "dataset generation and evaluation only; saved rewards are immutable",
                "true_training_environment_interactions": 0}
    return arrays, metadata


def rollout_controller(env, points, rng, *, start=None, max_steps=500, noise=.035, route=0):
    position = points[0].copy() if start is None else np.asarray(start).copy()
    index = 0; rows = []
    for _ in range(max_steps):
        action, index = env.controller(position, points, index, rng.normal(0, noise, env.dimension))
        successor, reward, dense, done, collision = env.transition(position, action)
        rows.append({"observations": env.observe(position), "next_observations": env.observe(successor),
                     "actions": action.astype(np.float32), "rewards": float(reward), "rewards_dense": float(dense),
                     "terminated": bool(done), "masks": float(not done), "terminals": 0., "truncated": False,
                     "route": int(route), "collision": bool(collision)})
        position = successor
        if done or (index == len(points)-1 and np.max(np.abs(position-points[-1])) < .035): break
    if rows:
        rows[-1]["terminals"] = 1.
        rows[-1]["truncated"] = not rows[-1]["terminated"]
    return rows


def _dense_path(env, points):
    """Controller waypoints only, never an unseen policy's evaluation rollout."""
    path = [points[0]]
    for first, last in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(last-first))/(env.action_scale*.8))))
        path.extend(np.linspace(first, last, count+1)[1:])
    return np.asarray(path)


def _split_retained(rows, keep):
    groups = []; current = []
    for row, accepted in zip(rows, keep):
        if not accepted:
            if current:
                current[-1]["terminals"] = 1.; current[-1]["truncated"] = not current[-1]["terminated"]
                groups.append(current); current = []
            continue
        current.append(dict(row))
    if current:
        current[-1]["terminals"] = 1.; current[-1]["truncated"] = not current[-1]["terminated"]
        groups.append(current)
    return groups


def navigation_data(*, dimension=2, stages=3, condition="stitching_supported", trajectories=100,
                    seed=2026, overlap_steps=6, gamma=.99, noise=.035):
    if condition not in CONDITIONS: raise ValueError(condition)
    if trajectories < 2 or overlap_steps < 0: raise ValueError("Need at least two trajectories and nonnegative overlap")
    env = Navigation(dimension=dimension, stages=stages, gamma=gamma)
    rng = np.random.RandomState(seed); episodes = []
    for trajectory in range(trajectories):
        # Include both useful route modes in each fixed dataset. Later paths mix
        # them independently; no method-specific map or controller is selected.
        choices = np.full(stages, trajectory % 2) if trajectory < 2 else (rng.rand(stages) > .25).astype(int)
        points = env.waypoints(choices); route = int(choices[0])
        if condition == "mixed_quality":
            if trajectory >= 2 and rng.rand() > .15:
                failed_stage = rng.randint(stages)
                prefix = [env.routes[i][int(choices[i])] for i in range(failed_stage)]
                dead_path = np.stack([env.routes[failed_stage][0][0], env.dead_ends[failed_stage]])
                failure_points = np.concatenate(prefix+[dead_path]) if prefix else dead_path
                rows = rollout_controller(env, failure_points, rng, noise=noise, route=2)
                # Retain failures near deceptive dead ends as continuing-task
                # timeouts; these rows never receive terminal success rewards.
                episodes.append(rows)
            else:
                episodes.append(rollout_controller(env, points, rng, noise=noise, route=route))
            continue
        path = _dense_path(env, points)
        window = max(12, int(np.ceil(len(path)/stages)))
        if overlap_steps >= window-2: raise ValueError("Overlap must be smaller than the fragment window")
        stride = window-overlap_steps
        for start in range(0, len(path)-1, stride):
            end = min(len(path), start+window+1)
            if end-start < 3: continue
            fragment = path[start:end]
            jitter = rng.normal(0, .012, dimension)
            position = fragment[0]+jitter
            if not env.valid(position): position = fragment[0]
            rows = rollout_controller(env, fragment, rng, start=position, max_steps=2*window+20, noise=noise, route=route)
            if condition in ("detour_supported_gap", "disconnected_support_control"):
                physical = env.physical(np.asarray([row['observations'] for row in rows]))
                successor = env.physical(np.asarray([row['next_observations'] for row in rows]))
                cut = .4+3*(stages//2)+1.1
                crosses_cut = (np.minimum(physical[:, 0], successor[:, 0]) < cut+.30) & (np.maximum(physical[:, 0], successor[:, 0]) > cut-.30)
                if condition == "detour_supported_gap":
                    crosses_cut &= (physical[:, -1] > .4) | (successor[:, -1] > .4)
                episodes.extend(_split_retained(rows, ~crosses_cut))
            else:
                episodes.append(rows)
    rows = []
    for episode, chunk in enumerate(episodes):
        for row in chunk: rows.append(dict(row, episode_id=episode))
    if not rows: raise ValueError("The requested dataset condition produced no transitions")
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    arrays = {key: value.astype(np.float32) if value.dtype.kind == 'f' else value for key, value in arrays.items()}
    metadata = {"kind": "complex_maze2d" if dimension == 2 else "navigation3d", "version": env.version,
                "map_id": env.map_id, "dimension": dimension, "stages": stages, "condition": condition,
                "dataset_seed": seed, "controller_paths": trajectories, "overlap_steps": overlap_steps,
                "noise_action_std": noise, "route_probability_narrow": .25, "gamma": gamma,
                "reward_primary": "sparse terminal success", "dense_control": "r + gamma*Phi(next) - Phi(current); terminal Phi=0",
                "potential": "bounded negative geometric goal distance divided by map diagonal; extra geometric information",
                "boundary_semantics": "success terminates; fragment and failure cutoffs truncate with bootstrap",
                "bounds": env.bounds.tolist(), "free_boxes": env.boxes.tolist(), "start": env.start.tolist(), "goal": env.goal.tolist(),
                "action_scale": env.action_scale, "reset_jitter": .07, "evaluation_horizon": env.horizon,
                "true_training_environment_interactions": 0}
    metadata['audit'] = audit_navigation(arrays, env)
    if condition != 'mixed_quality' and metadata['audit']['full_start_to_goal_episodes']:
        raise AssertionError("A stitching/control dataset accidentally contains a complete successful trajectory")
    expected = condition != 'disconnected_support_control'
    if metadata['audit']['fragment_graph']['connected'] != expected:
        raise AssertionError(f"Intended support control failed: {metadata['audit']['fragment_graph']}")
    return arrays, metadata


def fragment_connectivity(arrays, env, tolerance=.08):
    """Approximate support connectivity; short graph bridges require free geometry."""
    from scipy.spatial import cKDTree
    obs = env.physical(arrays['observations']); nxt = env.physical(arrays['next_observations'])
    points = np.concatenate([obs, nxt]); cell = tolerance/3
    _, first, inverse = np.unique(np.rint(points/cell).astype(int), axis=0, return_index=True, return_inverse=True)
    vertices = points[first]; adjacency = [set() for _ in vertices]
    for a, b in zip(inverse[:len(obs)], inverse[len(obs):]): adjacency[a].add(int(b))
    pairs = np.asarray(list(cKDTree(vertices).query_pairs(tolerance)), dtype=int).reshape(-1, 2)
    if len(pairs):
        allowed = covered_segments(vertices[pairs[:, 0]], vertices[pairs[:, 1]], env.boxes)
        for a, b in pairs[allowed]: adjacency[a].add(int(b)); adjacency[b].add(int(a))
    starts = np.flatnonzero(np.linalg.norm(vertices-env.start, axis=1) <= .16)
    goals = set(np.flatnonzero(np.linalg.norm(vertices-env.goal, axis=1) <= env.goal_radius))
    reached = set(map(int, starts)); frontier = list(reached)
    while frontier:
        node = frontier.pop()
        for neighbor in adjacency[node]-reached: reached.add(neighbor); frontier.append(neighbor)
    return {"connected": bool(reached & goals), "vertices": len(vertices), "reachable_vertices": len(reached),
            "bridge_tolerance_world_units": tolerance, "voxel_width": cell,
            "limitation": "Approximate finite-data graph, not exact continuous-policy support. Geometric segment checks reject wall-crossing bridges."}


def audit_navigation(arrays, env):
    boundaries = np.flatnonzero(arrays['terminals']); starts = np.r_[0, boundaries[:-1]+1]
    success = np.asarray([arrays['rewards'][start:end+1].sum() > 0 for start, end in zip(starts, boundaries)])
    global_start = np.linalg.norm(env.physical(arrays['observations'][starts])-env.start, axis=1) <= .16
    physical = env.physical(arrays['observations']); successor = env.physical(arrays['next_observations'])
    return {"transitions": len(physical), "episodes": len(starts), "episode_length_mean": float(np.mean(boundaries-starts+1)),
            "episode_success_fraction": float(success.mean()), "full_start_to_goal_episodes": int(np.sum(global_start & success)),
            "positive_reward_fraction": float(np.mean(arrays['rewards'] > 0)),
            "collision_fraction": float(np.mean(arrays['collision'])),
            "all_saved_moves_collision_safe": bool(np.all(covered_segments(physical, successor, env.boxes))),
            "route_transition_counts": {str(k): int(np.sum(arrays['route'] == k)) for k in np.unique(arrays['route'])},
            "fragment_graph": fragment_connectivity(arrays, env)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['complex_maze2d', 'navigation3d', 'bandit3d'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition', choices=CONDITIONS, default='stitching_supported')
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--stages', type=int, default=3)
    parser.add_argument('--overlap-steps', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--gap', action='store_true')
    args = parser.parse_args()
    if args.task == 'bandit3d': arrays, metadata = bandit_data(args.count, args.seed, args.gap)
    else:
        arrays, metadata = navigation_data(dimension=2 if args.task == 'complex_maze2d' else 3, stages=args.stages,
            condition=args.condition, trajectories=args.count, seed=args.seed, overlap_steps=args.overlap_steps)
    record = save_dataset(args.output, arrays, metadata)
    print(json.dumps(record, indent=2))


if __name__ == '__main__': main()
