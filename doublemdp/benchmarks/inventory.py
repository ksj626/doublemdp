"""Inventories extracted from pinned registrations, never optional runtime imports."""
from __future__ import annotations
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import types

ROOT=Path(__file__).resolve().parents[2]
SOURCES={
    "ogbench":{"repository":"https://github.com/seohongpark/ogbench","commit":"572788d97c2a6225b8edb7c420e304c04d1b3459","release":"1.2.0",
        "documentation":["https://github.com/seohongpark/ogbench#additional-features"],
        "native_alternatives":{"1.1.0":{"commit":"22ec8574276b962db5b5447c647508c522ba7ec9","tag_object":"3c817a55433862a28fe3cd2e8c4c7ed3baa09e7f","single_task_reward_timing":"post"}},
        "latest_audited":"1.2.2 changes NumPy compatibility and excludes MuJoCo3.9; inventory unchanged"},
    "d4rl":{"repository":"https://github.com/Farama-Foundation/D4RL","commit":"89141a689b0353b0dac3da5cba60da4b1b16254d","release":"1.1 legacy",
        "documentation":["https://github.com/Farama-Foundation/d4rl/wiki/Tasks"]},
    "robomimic":{"repository":"https://github.com/ARISE-Initiative/robomimic","commit":"d309eaecc18acf4152a830a895a6984b8ac71b05","release":"0.5.0 / core v1.5 assets",
        "dataset_repository_revision":"74fa018461f479cd9fd15b924a16103012096203",
        "documentation":["https://robomimic.github.io/docs/datasets/robomimic_v0.1.html","https://robomimic.github.io/docs/tutorials/reproducing_paper_results.html"],
        "historical_assets":"Original CoRL2021 offline_study uses robomimic v0.2.0; current robosuite1.5.1 assets are not claimed equivalent"}}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


class _Symbol(str):
    """An unevaluated backend reference, retained only as registry evidence."""
    def __getattr__(self,name):return _Symbol(str(self)+"."+name)
    def __call__(self,*args,**kwargs):return _Symbol(str(self)+"(...)")


class _Namespace(dict):
    def __missing__(self,key):return _Symbol(key)


def _registrations(path,extra=None):
    # Audited pinned files contain declarations/loops. Omit all backend imports
    # and functions; Flow simulator constructors become unevaluated symbols.
    tree=ast.parse(path.read_text())
    rows=[]
    namespace=_Namespace(dict(dict=dict,range=range,zip=zip,str=str,int=int,float=float,
        list=list,tuple=tuple,enumerate=enumerate,register=lambda **kw:rows.append(kw)))
    namespace.update(extra or {})
    tree.body=[node for node in tree.body if isinstance(node,(ast.Assign,ast.AnnAssign,ast.For,ast.If)) or
        isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=="register"]
    exec(compile(tree,str(path),"exec"),namespace)
    for row in rows:row["registration_file"]=str(path.relative_to(ROOT))
    return rows


def _source(name):
    directory=ROOT/"third_party"/name
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=directory,text=True).strip()
    if head!=SOURCES[name]["commit"]:raise ValueError(f"{name} reference commit differs: {head}")
    return directory


def _row(benchmark,identifier,**kwargs):
    row=dict(id=f"{benchmark}:{identifier}",benchmark=benchmark,release=SOURCES[benchmark]["release"],
        source_commit=SOURCES[benchmark]["commit"],source_repository=SOURCES[benchmark]["repository"],
        environment=identifier,task=None,dataset=identifier,modality="state",action_space="continuous",
        reward_convention=None,evaluation_horizon=None,role="training_dataset",aliases=[],
        backend=None,data_availability="not_checked",implementation_status="pending",execution_status="pending",
        blocking_reason=None,scientific_compatibility="compatible_continuous",transition_count=None,dataset_sha256=None)
    row.update(kwargs)
    if row["action_space"]=="discrete":row["scientific_compatibility"]="incompatible_unchanged_continuous_policy"
    return row


def ogbench_inventory():
    src=_source("ogbench")
    registrations={r["id"]:r for suite in ("locomaze","manipspace","powderworld")
        for r in _registrations(src/"ogbench"/suite/"__init__.py")}
    datasets=[]
    commands=src/"data_gen_scripts/commands.sh"
    for line_number,line in enumerate(commands.read_text().splitlines(),1):
        if not line.startswith("python ") or "--save_path=" not in line:continue
        args=dict(x[2:].split("=",1) for x in shlex.split(line) if x.startswith("--") and "=" in x)
        datasets.append(dict(name=Path(args["save_path"]).stem,env=args["env_name"],
            transitions=int(args["num_episodes"])*(int(args["max_episode_steps"])-1),
            source=f"data_gen_scripts/commands.sh#L{line_number}",generator_args=args,shards=1))
    assert len(datasets)==85 and len({d["name"] for d in datasets})==85
    for name in re.findall(r"^\s*- `([^`]+-100m-v0)`:", (src/"README.md").read_text(),re.M):
        base=name.replace("-100m","")
        env="-".join(base.split("-")[:-2]+["v0"])
        datasets.append(dict(name=name,env=env,transitions=100_000_000,source="README.md#additional-features",shards=100))
    assert len(datasets)==96
    rows=[]
    defaults={"pointmaze":1,"antmaze":1,"humanoidmaze":1,"antsoccer":4,"cube":2,"scene":2,"puzzle-3x3":4,"puzzle-4x4":4,"puzzle-4x5":2,"puzzle-4x6":2}
    for data in datasets:
        base=registrations[data["env"]]
        discrete=data["env"].startswith("powderworld")
        modality="image" if data["env"].startswith(("visual-","powderworld")) else "state"
        common=dict(dataset=data["name"],environment=data["env"],modality=modality,backend="ogbench_mujoco" if not discrete else "powderworld_numpy",
            action_space="discrete" if discrete else "continuous",evaluation_horizon=base["max_episode_steps"],
            transition_count=data["transitions"],count_kind="published_generator_target_not_local_verification",shards=data["shards"],
            official_source=SOURCES["ogbench"]["repository"]+"/blob/"+SOURCES["ogbench"]["commit"]+"/"+data["source"],
            dataset_url="https://rail.eecs.berkeley.edu/datasets/ogbench/"+data["name"]+(".npz" if data["shards"]==1 else "/"),
            registration_file=base["registration_file"],registration_kwargs=base.get("kwargs",{}),
            observation_stack=1,success_timing="post",data_availability="public_download",task_ids=[1,2,3,4,5])
        rows.append(_row("ogbench",data["name"],**common,protocol="goal_conditioned",api_name=data["name"].replace("-100m",""),
            reward_convention="goal-conditioned source observations; goal-sampling/relabeling must be explicitly configured"))
        if discrete:continue
        # Source add_oracle_reps explicitly supports these continuous families.
        oracle_name=data["name"].replace("-v0","-oraclerep-v0")
        rows.append(_row("ogbench",oracle_name,**common,protocol="goal_conditioned_oracle_goal",
            api_name=oracle_name.replace("-100m",""),goal_modality="source oracle representation",reward_convention="explicit oracle-goal extension"))
        for task in range(1,6):
            env=data["env"].replace("-v0",f"-singletask-task{task}-v0")
            if env not in registrations:raise ValueError(f"No official single-task registration for {env}")
            name=data["name"].replace("-v0",f"-singletask-task{task}-v0")
            reg=registrations[env]
            row=_row("ogbench",name,**dict(common,environment=env,success_timing="pre",task=task,task_ids=[task],
                registration_file=reg["registration_file"],registration_kwargs=reg["kwargs"]),
                protocol="reward_single_task",api_name=name.replace("-100m",""),reward_convention="r(s); successes minus task component count; source masks independent of sequence boundaries")
            family=data["env"].removeprefix("visual-").removesuffix("-v0")
            default=defaults.get(family,defaults.get(family.split("-")[0]))
            if task==default:row["aliases"]=["ogbench:"+data["name"].replace("-v0","-singletask-v0")]
            rows.append(row)
    return rows,dict(dataset_resources=len(datasets),base_datasets=85,large_100m_datasets=11,registered_environment_ids=len(registrations))


def d4rl_inventory():
    src=_source("d4rl")
    infos=types.SimpleNamespace(**runpy.run_path(str(src/"d4rl/infos.py")))
    rows=[]
    for path in sorted((src/"d4rl").glob("*/__init__.py")):
        if "register(" not in path.read_text():continue
        suite=path.parent.name
        for reg in _registrations(path,{"infos":infos}):
            name,kw=reg["id"],reg.get("kwargs",{})
            url=kw.get("dataset_url")
            row=_row("d4rl",name,backend=suite,task=name.rsplit("-",1)[0],dataset_version=name.rsplit("-",1)[-1],
                dataset_url=url,registration_file=reg["registration_file"],registration_kwargs=kw,entry_point=reg["entry_point"],
                evaluation_horizon=reg.get("max_episode_steps"),modality="image" if suite=="carla" else "state",
                action_space="discrete" if suite=="gym_minigrid" else "continuous",
                role="training_dataset" if url else "environment_without_released_dataset",
                data_availability="public_download" if url else "no_registered_dataset",
                reward_convention=kw.get("reward_type","saved source rewards; method-specific transforms separately configured"),
                ref_min_score=kw.get("ref_min_score"),ref_max_score=kw.get("ref_max_score"),
                official_source=SOURCES["d4rl"]["repository"]+"/blob/"+SOURCES["d4rl"]["commit"]+"/"+str(path.relative_to(src)),
                normalized_score="100*(raw_return-ref_min)/(ref_max-ref_min)")
            if not url:row["blocking_reason"]="No dataset registered for this environment; never fabricate an offline combination"
            if suite=="carla":row["external_prerequisite"]="Matching CARLA server/assets; rendering aliases preserved separately"
            if suite=="flow":
                row["external_prerequisite"]="Flow plus compatible SUMO binary"
                bound=1.5 if name.startswith('flow-merge') else 1.
                row['physical_action_bounds']={'low':-bound,'high':bound,
                    'source':'d4rl/flow/merge.py max_accel/max_decel' if bound==1.5 else 'd4rl/flow/__init__.py ring_env max_accel/max_decel'}
                row['policy_action_transform']='a_policy=a_physical/1.5; evaluation inverse exactly once' if bound==1.5 else 'identity, normalized [-1,1] acceleration command'
            if suite=='carla':row['physical_action_bounds']={'low':-1.,'high':1.,'source':'d4rl/carla/carla_env.py declared two-component action_space'}
            # These are rendering aliases of the identical underlying control task.
            if name in ("flow-ring-render-v0","flow-merge-render-v0","carla-town-render-v0"):
                row["alias_of"]="d4rl:"+(name.replace("-render","") if name.startswith("flow") else "carla-town-full-v0")
                row["role"]="render_alias"
            rows.append(row)
    assert len(rows)==195 and len({r["id"] for r in rows})==195
    return rows,dict(registered_ids=len(rows),registered_dataset_urls=sum(bool(r["dataset_url"]) for r in rows),
        suites=dict(Counter(r["backend"] for r in rows)))


def robomimic_inventory():
    src=_source("robomimic")
    definitions=runpy.run_path(str(src/"robomimic/__init__.py"))
    rows=[]
    for task,datasets in definitions["DATASET_REGISTRY"].items():
        for quality,formats in datasets.items():
            for form,record in formats.items():
                real=task.endswith("_real")
                image="image" in form or real
                raw=form=="raw" and not real
                url=record["url"]
                if url and not url.startswith("http"):
                    url=f"https://huggingface.co/datasets/{definitions['HF_REPO_ID']}/resolve/{SOURCES['robomimic']['dataset_repository_revision']}/{url}"
                rgb=(["image_side","image_wrist"] if task=="tool_hang_real" else ["image","image_wrist"]) if real else (
                    ["shouldercamera0_image","robot0_eye_in_hand_image","shouldercamera1_image","robot1_eye_in_hand_image"] if task=="transport" else
                    ["sideview_image","robot0_eye_in_hand_image"] if task=="tool_hang" else ["agentview_image","robot0_eye_in_hand_image"])
                low=[f"robot{robot}_{key}" for robot in range(2 if task=="transport" else 1) for key in ("eef_pos","eef_quat","gripper_qpos")]
                if real:low=["ee_pose","gripper_position"]
                row=_row("robomimic",f"{task}/{quality}/{form}",environment=task,task=task,dataset=f"{task}/{quality}",dataset_type=quality,hdf5_type=form,
                    modality="simulator_state_source" if raw else "image" if image else "state",role="raw_preprocessing_source" if raw else "training_dataset",
                    backend="real_robot" if real else "robosuite1.5.1",dataset_url=url,evaluation_horizon=record["horizon"],
                    reward_convention="dense" if "dense" in form else "sparse official extraction or saved annotation",
                    observation_keys=[] if raw else low+(rgb if image else ["object"]),camera_names=[k.removesuffix("_image") for k in rgb] if image and not real else [],
                    image_resolution=240 if task.startswith("tool_hang") else 120 if real else 84,
                    action_representation="recorded real-robot command; explicit finite action_bounds required" if real else "saved delta-controller actions; actions_abs requires explicit finite action_bounds",
                    env_args_source="HDF5 data.attrs.env_args",filter_keys_source="HDF5 mask/train and mask/valid; never combine held-out filters",
                    data_availability="requires_official_state_to_obs_extraction" if url is None else "public_download",
                    official_source=SOURCES["robomimic"]["repository"]+"/blob/"+SOURCES["robomimic"]["commit"]+"/robomimic/__init__.py",
                    extraction=dict(script="robomimic/scripts/dataset_states_to_obs.py",done_mode=2,shaped="dense" in form,copy_rewards=False,copy_dones=False) if url is None else None)
                if real:
                    row["evaluation_status"]="blocked_hardware"
                    row["blocking_reason"]="Real-robot training/playback is possible; learned-policy live rollout success requires the corresponding robot/hardware"
                    row['action_preprocessing_requirement']='Provide declared finite per-component action_bounds covering saved training commands; no implicit [-1,1] clipping of physical actions'
                rows.append(row)
    external=[dict(benchmark="robomimic_external_momart",task=task,dataset_type=quality,**record)
        for task,datasets in definitions["MOMART_DATASET_REGISTRY"].items() for quality,record in datasets.items()]
    return rows,dict(core_registry_entries=len(rows),training_combinations=sum(r["role"]=="training_dataset" for r in rows),
        raw_simulator_sources=sum(r["role"]=="raw_preprocessing_source" for r in rows),external_momart=external,
        other_external_families=[{"name":"MimicGen","source":"https://robomimic.github.io/docs/datasets/mimicgen.html","scope":"external library-supported release, not core registry"},
            {"name":"RoboTurk","source":"https://robomimic.github.io/docs/datasets/roboturk_pilot.html","scope":"external library-supported release, not core registry"}])


def build_inventory():
    rows,counts=[],{}
    for name,fn in (("ogbench",ogbench_inventory),("d4rl",d4rl_inventory),("robomimic",robomimic_inventory)):
        items,summary=fn();rows.extend(items);counts[name]=summary
    evidence_path=ROOT/"configs/benchmark_runtime_evidence.json"
    evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
    for row in rows:
        row["implementation_status"]="numeric_adapter_implemented; combination_validation_pending"
        row["runtime_status"]="not_individually_checked"
        row.update(evidence.get("exact_rows",{}).get(row["id"],{}))
        if row["backend"]=="carla":
            row["runtime_status"]="blocked_external_assets";row["blocking_reason"]=evidence.get("external_blockers",{}).get("d4rl:carla")
        if row["backend"]=="real_robot":row["runtime_status"]="blocked_hardware_evaluation"
        row["execution_status"]="pending_learning_experiments"
    return {"schema_version":1,"rows":rows,"counts":counts,"scope":"Pinned inventories; listed readiness and compatibility are independent; none of these declarations imply completed experiments"}


def inventory(benchmark=None):
    data=json.loads((ROOT/"configs/coverage_inventory.json").read_text())
    return [r for r in data["rows"] if benchmark is None or r["benchmark"]==benchmark]


def resolve(spec):
    if isinstance(spec,dict):return dict(spec)
    for row in inventory():
        if spec==row["id"] or spec in row.get("aliases",[]):return row
    raise KeyError(f"Unknown canonical benchmark spec: {spec}")


def source_manifest():
    result={}
    for name,record in SOURCES.items():
        src=_source(name)
        files=[p for p in src.rglob("*.py") if not any(part.startswith(".") for part in p.relative_to(src).parts)]
        files += [src/name for name in ("README.md","LICENSE","CHANGELOG.md") if (src/name).exists()]
        if name=="ogbench":files.append(src/"data_gen_scripts/commands.sh")
        result[name]={**record,"files_sha256":{str(p.relative_to(src)):sha256(p) for p in sorted(files)}}
    native=ROOT/"third_party/ogbench110"
    if native.exists():
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=native,text=True).strip()
        if head!="22ec8574276b962db5b5447c647508c522ba7ec9":raise ValueError("Native1.1 reference commit differs")
        result["ogbench_1_1"]={"repository":SOURCES["ogbench"]["repository"],"commit":head,"version":"1.1.0",            "tag_object":"3c817a55433862a28fe3cd2e8c4c7ed3baa09e7f","files_sha256":{str(path.relative_to(native)):sha256(path) for path in sorted(native.rglob("*.py"))}}
    result["auxiliary_runtime_sources"]={
        "mjrl":{"repository":"https://github.com/aravindr93/mjrl","commit":"3871d93763d3b49c4741e6daeaebbc605fe140dc"},
        "flow":{"repository":"https://github.com/flow-project/flow","commit":"a511c41c48e6b928bb2060de8ad1ef3c3e3d9554","sumo":"1.20.0 compatibility runtime; original version equivalence unestablished"},
        "carla":{"required_release":"0.9.8","official_setup":"https://github.com/Farama-Foundation/d4rl/wiki/CARLA-Setup","status":"matching server/assets/PythonAPI externally unavailable"}}
    return result
