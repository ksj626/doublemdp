import json
from pathlib import Path
from collections import Counter
from doublemdp.benchmarks.inventory import inventory,resolve,ROOT


def test_complete_source_counts_and_discrete_compatibility():
    data=json.loads((ROOT/"configs/coverage_inventory.json").read_text())
    rows=data["rows"]
    assert len(rows)==len({r["id"] for r in rows})==892
    assert Counter(r["benchmark"] for r in rows)=={"ogbench":654,"d4rl":195,"robomimic":43}
    discrete=[r for r in rows if r["action_space"]=="discrete"]
    assert len(discrete)==5
    assert all(r["scientific_compatibility"]=="incompatible_unchanged_continuous_policy" for r in discrete)
    assert all(r["scientific_compatibility"]=="compatible_continuous" for r in rows if r["action_space"]=="continuous")
    assert all(r["execution_status"]=="pending_learning_experiments" for r in rows)


def test_no_fabricated_robomimic_combinations_or_hidden_image_extraction():
    rows=inventory("robomimic")
    assert sum(r["role"]=="training_dataset" for r in rows)==31
    assert sum(r["role"]=="raw_preprocessing_source" for r in rows)==12
    assert not any(r["task"]=="tool_hang" and r["dataset_type"] in ("mg","mh","paired") for r in rows)
    assert {r["task"] for r in rows if r["dataset_type"]=="paired"}=={"can"}
    images=[r for r in rows if r["modality"]=="image" and r["backend"]!="real_robot"]
    assert len(images)==14 and all(r["extraction"]["done_mode"]==2 for r in images)
    assert all("object" not in r["observation_keys"] for r in images)
    assert {resolve(f"robomimic:transport/{quality}/image")["evaluation_horizon"] for quality in ("ph","mh")}=={700,1100}


def test_single_task_aliases_large_datasets_and_optional_suites_remain_visible():
    default=resolve("ogbench:scene-play-singletask-v0")
    assert default["id"]=="ogbench:scene-play-singletask-task2-v0"
    assert default["success_timing"]=="pre"
    large=resolve("ogbench:cube-octuple-play-100m-singletask-task1-v0")
    assert large["shards"]==100 and large["transition_count"]==100_000_000
    rows=inventory("d4rl")
    assert set(r["backend"] for r in rows)=={"gym_mujoco","locomotion","pointmaze","hand_manipulation_suite","kitchen","gym_bullet","pointmaze_bullet","gym_minigrid","flow","carla"}
    assert sum(bool(r["dataset_url"]) for r in rows)==183
    assert resolve("d4rl:carla-town-render-v0")["alias_of"]=="d4rl:carla-town-full-v0"
