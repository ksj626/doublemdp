"""Optional critic target rules; native Diffusion-QL bypasses this module."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


class BatchRenorm(nn.Module):
    """CrossQ batch renormalization with checkpointed inference statistics."""
    def __init__(self, size, cfg):
        super().__init__()
        self.momentum = cfg['normalization_momentum']
        self.epsilon = cfg['normalization_epsilon']
        self.warmup = cfg['normalization_warmup']
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))
        self.register_buffer('running_mean', torch.zeros(size))
        self.register_buffer('running_var', torch.ones(size))
        self.register_buffer('steps', torch.zeros((), dtype=torch.long))

    def forward(self, x):
        if not self.training:
            return (x - self.running_mean) * torch.rsqrt(self.running_var + self.epsilon) * self.weight + self.bias
        mean = x.mean(dim=0)
        variance = (x.square().mean(dim=0) - mean.square()).clamp_min(0)
        std = torch.sqrt(variance + self.epsilon)
        running_std = torch.sqrt(self.running_var + self.epsilon)
        r = (std / running_std).detach().clamp(1 / 3, 3)
        d = ((mean - self.running_mean) / running_std).detach().clamp(-5, 5)
        active = self.steps >= self.warmup
        # Released CrossQ normalizes custom moments, with epsilon added after
        # the variance correction. Preserve a finite zero-variance subgradient.
        raw_std = torch.where(variance > 0, torch.sqrt(torch.where(variance > 0, variance, torch.ones_like(variance))), torch.zeros_like(variance))
        custom_mean = torch.where(active, mean - d * raw_std / r, mean)
        custom_var = torch.where(active, variance / r.square(), variance)
        result = (x - custom_mean) * torch.rsqrt(custom_var + self.epsilon) * self.weight + self.bias
        with torch.no_grad():
            self.running_mean.lerp_(mean, 1 - self.momentum)
            self.running_var.lerp_(variance, 1 - self.momentum)
            self.steps.add_(1)
        return result


def configure(learner):
    cfg = learner.target_learning
    mode = cfg['mode']
    if mode == 'native':
        return
    if mode == 'crossq':
        # Keep source hidden widths, activations, and any explicit image encoder.
        critic = getattr(learner.critic, 'base', learner.critic)
        for name in ('q1_model', 'q2_model'):
            layers = list(getattr(critic, name).children())
            normalized = [BatchRenorm(layers[0].in_features, cfg)]
            for layer in layers:
                normalized.append(layer)
                if isinstance(layer, nn.Mish):
                    normalized.append(BatchRenorm(normalized[-2].out_features, cfg))
            setattr(critic, name, nn.Sequential(*normalized))
        learner.critic.to(learner.device).eval()
        learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=3e-4)
        if learner.lr_decay:
            from torch.optim.lr_scheduler import CosineAnnealingLR
            learner.critic_lr_scheduler = CosineAnnealingLR(learner.critic_optimizer, T_max=learner.lr_maxt, eta_min=0.)
    learner.critic_target = deepcopy(learner.critic).requires_grad_(False) if mode == 'functional_regularized' else learner.critic


def update_critic(learner, state, action, next_state, reward, not_done):
    cfg = learner.target_learning
    mode = cfg['mode']
    batch_size = len(state)
    samples = 10 if learner.max_q_backup else 1
    next_obs = next_state.repeat_interleave(samples, dim=0)
    with torch.no_grad():
        next_actions = learner.ema_model(next_obs)

    def reduce_next(qs):
        qs = [q.reshape(batch_size, samples).max(1, keepdim=True).values for q in qs]
        return torch.minimum(*qs)

    with torch.no_grad():
        frozen_next = tuple(q.detach() for q in learner.critic(next_obs, next_actions))
        target = reward + not_done * learner.discount * reduce_next(frozen_next)
        reference = tuple(q.detach() for q in learner.critic_target(state, action)) if mode == 'functional_regularized' else None

    def objective():
        if mode == 'crossq':
            # Replication keeps the two populations equally weighted even for max-Q backup.
            obs = torch.cat([state.repeat_interleave(samples, 0), next_obs], 0)
            acts = torch.cat([action.repeat_interleave(samples, 0), next_actions], 0)
            learner.critic.train()
            joint = learner.critic(obs, acts)
            learner.critic.eval()
            current = tuple(q[:batch_size * samples].reshape(batch_size, samples).mean(1, keepdim=True) for q in joint)
            future = tuple(q[batch_size * samples:] for q in joint)
            td_target = (reward + not_done * learner.discount * reduce_next(future)).detach()
        else:
            current = learner.critic(state, action)
            td_target = target
        td = sum(F.mse_loss(q, td_target) for q in current)
        penalty = td.new_zeros(())
        if mode == 'functional_regularized':
            penalty = cfg['kappa'] * sum(F.mse_loss(q, anchor) for q, anchor in zip(current, reference))
        elif mode == 'self_regularized':
            future = learner.critic(next_obs, next_actions)
            penalty = cfg['self_regularized_weight'] * sum(F.mse_loss(q, anchor) for q, anchor in zip(future, frozen_next))
        return td + penalty, td, penalty

    limit = cfg['self_regularized_steps'] if mode == 'self_regularized' else 1
    initial = None
    for iteration in range(limit):
        loss, td, penalty = objective()
        initial = loss.detach() if initial is None else initial
        learner.critic_optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(learner.critic.parameters(), learner.grad_norm) if learner.grad_norm > 0 else loss.new_zeros(())
        learner.critic_optimizer.step()
        if mode == 'self_regularized':
            with torch.no_grad():
                final_loss, _, _ = objective()
            if iteration >= 1 and final_loss < cfg['self_regularized_alpha'] * initial:
                break
    return loss.detach(), target, grad_norm, iteration + 1, penalty.detach()


def update_reference(learner):
    if learner.target_learning['mode'] == 'functional_regularized' and (learner.step + 1) % learner.target_learning['reference_period'] == 0:
        learner.critic_target.load_state_dict(learner.critic.state_dict())
