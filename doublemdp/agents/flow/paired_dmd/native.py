"""03. Local DMD with a corrected Bellman bootstrap (paired_dmd).

Identical to local_dmd, including its Q-Flow teacher, except the outer critic's next-state
bootstrap. The pair already drawn for DMD at c=s' estimates the teacher-minus-student value gap (P5):
    Y_K = R + Gamma (Q_bar(s', G_K(s', z_b)) + K [U_bar_{J+1}(s', A) - U_bar_{J+1}(s', B)]),
with U_bar_K = Q_bar by dispatch. Its bias relative to the full teacher rollout vanishes when the
suffix values are exact or every local marginal discrepancy vanishes (P6).
"""
import jax
import jax.numpy as jnp
import ml_collections

from ..local_dmd.native import LocalDMDAgent
from ..qflow_dmd import (COMMON, LOCAL, aggregate, clean_critic, conditioning, generator, paired_correction, sg,
                         time_critic)


class PairedDMDAgent(LocalDMDAgent):
    NAME = 'paired_dmd'

    def clean_label(self, batch, pair, key):
        cfg, net, steps = self.config, self.network, self.config['flow_steps']
        c = conditioning(batch)  # s' on continuing rows, where the pair was drawn; Gamma=0 elsewhere
        noise = jax.random.normal(key, batch['actions'].shape)
        endpoint = generator(net, cfg, c, noise, jnp.full(noise.shape[0], steps, jnp.int32))
        plugin = aggregate(clean_critic(net, 'target_critic', cfg, c, endpoint), cfg)

        def step_value(observations, x, index):
            clean = aggregate(clean_critic(net, 'target_critic', cfg, observations, x), cfg)
            inner = aggregate(time_critic(net, 'target_tc_critic', cfg, observations, x, index), cfg)
            return jnp.where(index >= steps, clean, inner)
        correction = paired_correction(step_value, cfg, c, pair)
        label = sg(cfg['reward_scale'] * batch['rewards'] + cfg['discount'] * batch['masks'] * (plugin + correction))
        return label, {'bootstrap/plugin': plugin.mean(), 'bootstrap/correction': correction.mean(),
                       'bootstrap/correction_std': correction.std()}


def get_config():
    return ml_collections.ConfigDict(dict(COMMON, agent_name='paired_dmd', **LOCAL))
