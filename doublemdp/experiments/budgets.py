"""Scale budget-dependent schedules for controlled comparisons."""
import math
from doublemdp.registry import RQL_METHODS


def budget_adaptation(method, agent, steps):
    """Budget-dependent schedules, with behavior pretraining inside total work."""
    result = {}
    for name in ('max_steps', 'lr_decay_steps', 'decay_steps'):
        if name in agent and agent[name] is not None:
            result[name] = steps
    if 'batch_size' in agent:
        result['batch_size'] = 256
    if method in RQL_METHODS:
        result['h'] = 1
    if 'horizon_length' in agent:
        result['horizon_length'] = 1
    if method in ('ce_dmd', 'fm_dmd'):
        # The frozen behavior score is pretrained inside the outer budget.
        result['behavior_pretrain_steps'] = steps // 5
    if method == 'fake_dmd':
        # As above; the behavior velocity needs at least one fit before it is frozen.
        result['behavior_pretrain_steps'] = max(1, steps // 5)
    if method == 'diffusion_ql':
        # This adapter advances its scheduler once per scheduler_interval,
        # so T_max must be expressed in those ticks rather than raw updates.
        interval = max(1, min(1000, steps))
        result.update(device='cuda:0', scheduler_interval=interval,
                      lr_maxt=max(1, math.ceil(steps / interval)))
    if method == 'bdpo':
        pretrain = steps // 2
        train = steps - pretrain
        result.update(pretrain_steps=pretrain, train_steps=train,
                      warmup_steps=max(1, round(train * .025)),
                      diffusion=dict(actor=dict(lr_decay_steps=train)),
                      critic=dict(lr_decay_steps=train))
    return result

