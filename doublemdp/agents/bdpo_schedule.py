"""Pinned FlowRL loop counts, separate from the historical paper-budget runner.

The source evaluates before updates in inclusive Python ranges. Its final
reported state precedes the last RL update; diagnostic batches are consumed
even though BDPO's inherited compute_statistics returns None.
"""
from copy import deepcopy


def source_loop_settings(agent, interval):
    agent = deepcopy(agent)
    pretrain, train = int(agent['pretrain_steps']), int(agent['train_steps'])
    pretrain_updates = pretrain + 1 if pretrain > 0 else 0
    agent['pretrain_steps'] = pretrain_updates
    return agent, dict(
        training_steps=pretrain_updates + train + 1,
        source_loop=dict(pretrain_last_index=pretrain, train_last_index=train,
                         pretrain_updates=pretrain_updates, statistics_interval=2000,
                         evaluation_interval=int(interval)),
        evaluation_checkpoints=[pretrain_updates + (train // int(interval)) * int(interval)],
        checkpoint_rule='last_source_evaluation_before_final_unsaved_RL_update',
    )


def evaluation_due(step, schedule):
    pretrain = schedule['pretrain_updates']
    interval = schedule['evaluation_interval']
    if 0 <= step < pretrain:
        return step % interval == 0
    index = step - pretrain
    return 0 <= index <= schedule['train_last_index'] and index % interval == 0


def consume_statistics_batch(dataset, agent, schedule, batch_size):
    """Consume precisely the source's unused batch, without optimizer/RNG calls."""
    agent = getattr(agent, 'native', agent)
    if not agent._is_pretraining and agent._n_training_steps % schedule['statistics_interval'] == 0:
        dataset.sample(batch_size)

