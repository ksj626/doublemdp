"""Fixed-map chamber mazes and a context-balanced finite-support 3D bandit."""
from __future__ import annotations
from itertools import product
import numpy as np
from gymnasium import spaces


def covered_segments(starts, ends, boxes):
    """Exact closed-segment coverage by a union of axis-aligned free boxes.

    Slab intersection gives an interval in segment time for each box. A move is
    allowed only when their merged intervals cover all of [0,1]. Endpoint-only
    checks would incorrectly allow tunneling across a gap between chambers.
    """
    starts, ends = np.broadcast_arrays(np.asarray(starts, float), np.asarray(ends, float))
    shape = starts.shape[:-1]; dim = starts.shape[-1]
    start = starts.reshape(-1, dim); delta = ends.reshape(-1, dim)-start
    low, high = np.asarray(boxes)[:, 0], np.asarray(boxes)[:, 1]
    parallel = np.abs(delta[:, None]) < 1e-13
    safe = np.where(parallel, 1., delta[:, None])
    a, b = (low-start[:, None])/safe, (high-start[:, None])/safe
    entry = np.maximum(np.where(parallel, -np.inf, np.minimum(a, b)).max(-1), 0)
    leave = np.minimum(np.where(parallel, np.inf, np.maximum(a, b)).min(-1), 1)
    outside = np.any(parallel & ((start[:, None] < low) | (start[:, None] > high)), axis=-1)
    valid = ~outside & (entry <= leave)
    order = np.argsort(np.where(valid, entry, np.inf), axis=1)
    entry = np.take_along_axis(entry, order, 1)
    leave = np.take_along_axis(leave, order, 1)
    valid = np.take_along_axis(valid, order, 1)
    reach = np.zeros(len(start)); connected = np.ones(len(start), bool)
    for column in range(len(low)):
        usable = valid[:, column] & (entry[:, column] <= reach+1e-12)
        reach = np.where(usable, np.maximum(reach, leave[:, column]), reach)
    return (connected & (reach >= 1-1e-12)).reshape(shape)


def _tube(a, b, width):
    return np.stack([np.minimum(a, b)-width, np.maximum(a, b)+width])


class Navigation:
    """Observed position on one fixed map; timeouts are reporting cutoffs.

    Each stage has a short narrow elevated branch, a longer wide branch and a
    forward-facing cul-de-sac. The stage count changes physical distance and
    required decisions, not just a time-limit setting. Train maps separately.
    """
    version = "chambers-v1"
    action_scale = .12
    goal_radius = .14

    def __init__(self, dimension=2, stages=3, horizon=500, gamma=.99, reward="sparse", **kwargs):
        if dimension not in (2, 3) or stages < 2:
            raise ValueError("Sequential diagnostics require 2D/3D and at least two route choices")
        self.dimension, self.stages, self.horizon = dimension, int(stages), int(horizon)
        self.gamma, self.reward_mode = float(gamma), reward
        self.start = np.zeros(dimension); self.start[0] = .4
        self.goal = np.zeros(dimension); self.goal[0] = 3*stages
        self.bounds = np.array([[0]+[-1.9]*(dimension-1), [3*stages+.4]+[1.2]*(dimension-1)])
        self.routes = []; boxes = []; self.dead_ends = []
        for stage in range(stages):
            fork = np.zeros(dimension); fork[0] = .4+3*stage
            join = fork.copy(); join[0] += 2.2
            branches = []
            for route in (0, 1):
                if dimension == 2:
                    offset = np.array([0, .8 if route == 0 else -1.5])
                    points = [fork, fork+offset, join+offset, join]
                else:
                    offset = np.array([0, 0, .8]) if route == 0 else np.array([0, -1.2, -.7])
                    vertical = np.array([0, 0, offset[2]])
                    points = [fork, fork+vertical, fork+offset, join+offset, join+vertical, join]
                points = np.asarray(points)
                branches.append(points)
                width = .105 if route == 0 else .26
                boxes.extend(_tube(a, b, width) for a, b in zip(points[:-1], points[1:]))
            self.routes.append(branches)
            dead = fork.copy(); dead[0] += 1.5
            boxes.append(_tube(fork, dead, .18)); self.dead_ends.append(dead)
            destination = self.goal if stage == stages-1 else np.array([fork[0]+3]+[0]*(dimension-1))
            boxes.append(_tube(join, destination, .23))
            boxes.extend(_tube(p, p, .28) for p in (fork, join))
        self.boxes = np.asarray(boxes)
        self.observation_space = spaces.Box(0., 1., (dimension,), np.float32)
        self.action_space = spaces.Box(-1., 1., (dimension,), np.float32)
        self.rng = np.random.RandomState(0); self.position = self.start.copy(); self.steps = 0

    def observe(self, states):
        return ((np.asarray(states)-self.bounds[0])/(self.bounds[1]-self.bounds[0])).astype(np.float32)

    def physical(self, observations):
        return self.bounds[0]+np.asarray(observations)*(self.bounds[1]-self.bounds[0])

    def valid(self, states):
        return covered_segments(states, states, self.boxes)

    def transition(self, positions, actions):
        positions, actions = np.broadcast_arrays(np.asarray(positions, float), np.asarray(actions, float))
        executed = np.clip(actions, -1, 1)
        candidate = positions+self.action_scale*executed
        collision = ~covered_segments(positions, candidate, self.boxes)
        successor = np.where(collision[..., None], positions, candidate)
        terminal_start = np.linalg.norm(positions-self.goal, axis=-1) <= self.goal_radius
        successor = np.where(terminal_start[..., None], positions, successor)
        terminal = np.linalg.norm(successor-self.goal, axis=-1) <= self.goal_radius
        reward = (terminal & ~terminal_start).astype(float)
        scale = float(np.linalg.norm(self.bounds[1]-self.bounds[0]))
        phi = np.where(terminal_start, 0, -np.linalg.norm(positions-self.goal, axis=-1)/scale)
        next_phi = np.where(terminal, 0, -np.linalg.norm(successor-self.goal, axis=-1)/scale)
        return successor, reward, reward+self.gamma*next_phi-phi, terminal, collision

    def reset(self, *, seed=None, options=None):
        if seed is not None: self.rng = np.random.RandomState(seed)
        position = (options or {}).get("position")
        self.position = self.start+self.rng.uniform(-.07, .07, self.dimension) if position is None else np.asarray(position, float).copy()
        if not self.valid(self.position): raise ValueError("Reset position is outside the fixed free geometry")
        self.steps = 0
        return self.observe(self.position), {"map": self.map_id}

    def step(self, action):
        raw = np.asarray(action, float)
        successor, sparse, dense, terminal, collision = self.transition(self.position, raw)
        displacement = float(np.linalg.norm(successor-self.position)); self.position = successor; self.steps += 1
        info = {"success": float(terminal), "sparse_reward": float(sparse), "collision": bool(collision),
                "path_length": displacement, "raw_action": raw.copy(), "executed_action": np.clip(raw, -1, 1),
                "action_saturation": float(np.mean(np.abs(raw) > 1)),
                "dead_end": bool(min(np.linalg.norm(self.position-p) for p in self.dead_ends) < .25)}
        return self.observe(self.position), float(dense if self.reward_mode == "dense" else sparse), bool(terminal), self.steps >= self.horizon and not terminal, info

    @property
    def map_id(self):
        return f"{self.version}-{self.dimension}d-stages{self.stages}"

    def waypoints(self, choices=None):
        choices = [0]*self.stages if choices is None else choices
        return np.concatenate([self.routes[i][int(choice)] for i, choice in enumerate(choices)]+[self.goal[None]])

    def controller(self, position, points, index, noise=None):
        while index < len(points)-1 and np.max(np.abs(position-points[index])) < .035:
            index += 1
        action = np.clip((points[index]-position)/self.action_scale, -1, 1)
        if noise is not None: action += noise
        return np.clip(action, -1, 1), index

    def render(self, *, trajectory=None, size=512, camera=(25, -58)):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import Rectangle
        fig = Figure(figsize=(size/100, size/100), dpi=100); canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, projection="3d" if self.dimension == 3 else None)
        if self.dimension == 2:
            for low, high in self.boxes: ax.add_patch(Rectangle(low, *(high-low), color="#d8e3e9", linewidth=0))
            ax.set(xlim=self.bounds[:, 0], ylim=self.bounds[:, 1], aspect="equal", xlabel="physical x", ylabel="physical y")
        else:
            for low, high in self.boxes:
                corners = np.asarray(list(product(*zip(low, high))))
                for i, a in enumerate(corners):
                    for b in corners[i+1:]:
                        if np.sum(a != b) == 1: ax.plot(*np.stack([a, b]).T, color="#8ba2b1", alpha=.18, linewidth=.6)
            ax.set(xlim=self.bounds[:, 0], ylim=self.bounds[:, 1], zlim=self.bounds[:, 2], xlabel="physical x", ylabel="physical y", zlabel="physical z")
            ax.view_init(*camera); ax.set_box_aspect(self.bounds[1]-self.bounds[0])
        ax.scatter(*self.goal, marker="*", color="#e4ae32", s=100)
        if trajectory is not None:
            path = np.asarray(trajectory); ax.plot(*path.T, color="#245b92", linewidth=1.4)
        ax.scatter(*self.position, color="#b62c49", s=35)
        ax.set_title(self.map_id); fig.tight_layout(); canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    def close(self): pass


class Bandit3D:
    """Eight uniform balls; the best mode is rare in every discrete context."""
    radius = .16
    centers = .58*np.asarray(list(product((-1, 1), repeat=3)), dtype=float)
    base_weights = np.array([.27, .23, .19, .14, .08, .05, .025, .015])
    base_rewards = np.array([.05, .08, .10, .12, .18, .25, .7, 1.])
    contexts = 3

    def __init__(self, gap=False, **kwargs):
        self.gap = gap; self.rng = np.random.RandomState(0); self.context = 0; self.last_action = np.zeros(3)
        self.observation_space = spaces.Box(0, 1, (self.contexts,), np.float32)
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)

    def weights(self, context):
        weights = self.base_weights.copy()
        if self.gap: weights[-1] = 0
        return np.roll(weights/weights.sum(), int(context))

    def reward(self, actions, context):
        distances = np.linalg.norm(np.asarray(actions)[..., None, :]-self.centers, axis=-1)
        mode = np.argmin(distances, axis=-1)
        return self.base_rewards[(mode-np.asarray(context)) % 8]*np.exp(-.5*(distances.min(-1)/.23)**2)

    def density(self, actions, context):
        inside = np.linalg.norm(np.asarray(actions)[..., None, :]-self.centers, axis=-1) <= self.radius
        weights = np.asarray([self.weights(c) for c in np.asarray(context).reshape(-1)])
        result = (inside.reshape(-1, 8)*weights).sum(-1)/(4*np.pi*self.radius**3/3)
        return result.reshape(inside.shape[:-1])

    def support_distance(self, actions, context):
        distances = np.linalg.norm(np.asarray(actions)[..., None, :]-self.centers, axis=-1)
        contexts = np.broadcast_to(context, distances.shape[:-1])
        weights = np.asarray([self.weights(c) for c in contexts.reshape(-1)]).reshape(distances.shape)
        return np.maximum(0, np.where(weights > 0, distances, np.inf).min(-1)-self.radius)

    def reset(self, *, seed=None, options=None):
        if seed is not None: self.rng = np.random.RandomState(seed)
        self.context = int((options or {}).get("context", self.rng.randint(self.contexts)))
        return np.eye(self.contexts, dtype=np.float32)[self.context], {}

    def step(self, action):
        raw = np.asarray(action, float); self.last_action = np.clip(raw, -1, 1)
        reward = float(self.reward(self.last_action, self.context))
        return np.eye(self.contexts, dtype=np.float32)[self.context], reward, True, False, {
            "raw_action": raw, "executed_action": self.last_action, "action_saturation": float(np.mean(np.abs(raw) > 1)),
            "support_distance": float(self.support_distance(self.last_action, self.context)), "context": self.context}

    def render(self, *, size=512, camera=(25, -58), samples=None):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(size/100, size/100), dpi=100); canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, projection="3d")
        colors = self.base_rewards[(np.arange(8)-self.context) % 8]
        ax.scatter(*self.centers.T, c=colors, vmin=0, vmax=1, cmap="viridis", s=180, alpha=.4)
        points = self.last_action[None] if samples is None else np.asarray(samples)
        ax.scatter(*points.T, color="#b62c49", s=30, label="executed action")
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xlabel="action x", ylabel="action y", zlabel="action z",
               title=f"3D bandit: context {self.context}, one environment step")
        ax.view_init(*camera); ax.set_box_aspect((1, 1, 1)); ax.legend(); fig.tight_layout(); canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    def close(self): pass


def make_toy(name, **kwargs):
    if name == "bandit3d": return Bandit3D(**kwargs)
    if name in ("complex_maze2d", "navigation3d"):
        return Navigation(dimension=2 if name == "complex_maze2d" else 3, **kwargs)
    raise ValueError(f"Unknown expanded toy: {name}")
