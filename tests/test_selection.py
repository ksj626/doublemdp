import copy
import numpy as np
from doublemdp.experiments.selection import SelectionTracker
from test_simple_diffusion_sources import module,ROOT


def config(method,budget=10,interval=2,**protocol):
    return dict(method=method,profile='native_reproduction',steps=budget,eval_episodes=3,seed=0,output='/tmp/selection-test-only',protocol=dict(eval_interval=interval,checkpoint_rule='source_protocol',**protocol))


def test_dql_exact_source_earlystop_rank_ambiguity_and_resume(tmp_path):
    original=module('selection_original_earlystop',ROOT/'third_party/diffusion-ql/utils/utils.py',selected=['EarlyStopping'])
    stop=original.EarlyStopping(tolerance=1,min_delta=0.);tracker=SelectionTracker(config('diffusion_ql',early_stop=True,top_k=1));previous=100.
    for index,loss in enumerate((3.,2.,1.,1.5)):
        for step in (index*2+1,index*2+2):tracker.record_update(step,{'bc_loss':loss})
        tracker.record_evaluation(step,{'return_mean':1000-index*100},episodes=3,checkpoint_sha256=str(step))
        assert tracker.should_stop==stop(previous,loss);previous=loss
        restored=SelectionTracker(tracker.config);restored.load_state_dict(copy.deepcopy(tracker.state_dict()));tracker=restored
    result=tracker.finalize(tmp_path,8)
    assert result['complete'] and not result['training_budget_complete'] and result['native_early_stop']
    expected=np.flatnonzero(np.argsort([3.,2.,1.,1.5])==1)[0]
    assert result['selected_evaluations'][0]['step']==2*(expected+1)==6
    tracker.protocol['rank_variant']='intended_kth_smallest'
    assert tracker.finalize(tmp_path/'corrected',8)['selected_evaluations'][0]['step']==8
    assert result['selection_uses_environment_score'] is False


def test_dac_final_deque5_mean_missing_episode_evidence_fails(tmp_path):
    tracker=SelectionTracker(config('dac',budget=60,interval=10))
    for step in range(1,61):
        tracker.record_update(step,{})
        if tracker.evaluation_requests(step):tracker.record_evaluation(step,{'return_mean':1000. if step==10 else step},episodes=3,checkpoint_sha256=str(step))
    result=tracker.finalize(tmp_path,60)
    assert result['complete'] and result['aggregates'][0]['metrics']['return_mean']==40.
    tracker.records[-1]['episodes']=2
    assert not tracker.finalize(tmp_path,60)['complete']


def test_idql_source_loop_index_candidates_no_selected_winner(tmp_path):
    tracker=SelectionTracker(config('idql',budget=7,interval=2,evaluation_candidate_sweep=[2,4]))
    assert not tracker.evaluation_requests(2)
    for step in range(1,8):
        tracker.record_update(step,{})
        for request in tracker.evaluation_requests(step):
            count=request['candidate_count'];assert request['output_suffix'].endswith(str(count))
            tracker.record_evaluation(step,{'return_mean':float(count)},candidate_count=count,episodes=3,checkpoint_sha256=str(step))
    result=tracker.finalize(tmp_path,7)
    assert result['complete'] and len(result['aggregates'])==2
    assert result['candidate_sweep_has_selected_winner'] is False
    tracker.records.pop()
    assert not tracker.finalize(tmp_path,7)['complete']


def test_legacy_tracker_without_loss_buffer_restores_only_when_no_partial_native_window():
    import pytest
    tracker=SelectionTracker(dict(method='iql',profile='integration_smoke',steps=20,eval_episodes=2,protocol={}))
    tracker.record_update(1,{});state=tracker.state_dict();state.pop('window_losses')
    restored=SelectionTracker(tracker.config);restored.load_state_dict(state);assert restored.last_step==1
    native=SelectionTracker(config('diffusion_ql',early_stop=True));native.record_update(1,{'bc_loss':2.})
    state=native.state_dict();state.pop('window_losses')
    with pytest.raises(ValueError,match='partial BC window'):SelectionTracker(native.config).load_state_dict(state)


def test_native_iql_and_rebrac_source_evaluation_timing():
    from doublemdp.experiments.configuration import resolve_config
    import yaml
    iql=resolve_config('iql','d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    assert iql['eval_interval']==iql['protocol']['eval_interval']==5000
    assert SelectionTracker(iql).evaluation_requests(5000)
    assert not SelectionTracker(iql).evaluation_requests(4999)
    cfg=resolve_config('rebrac','d4rl:halfcheetah-medium-v2','native_reproduction')['config']
    source=yaml.safe_load((ROOT/'third_party/rebrac/configs/rebrac/halfcheetah/halfcheetah_medium.yaml').read_text())
    expected=[(epoch+1)*source['num_updates_on_epoch'] for epoch in range(source['num_epochs'])
              if epoch%source['eval_every']==0 or epoch==source['num_epochs']-1]
    tracker=SelectionTracker(cfg)
    actual=[step for step in range(1000,cfg['steps']+1,1000) if tracker.evaluation_requests(step)]
    assert actual==expected and actual[:2]==[1000,6000] and actual[-1]==1000000
