"""Private subprocess endpoint for incompatible simulator stacks."""
import contextlib
import importlib
import importlib.metadata
import json
import os
import sys
import traceback
import numpy as np
from .bridge import encode,decode
from .common import policy_observation


def _robomimic_camera_options(file,keys,*,demos=None,camera_names=None,camera_heights=None,camera_widths=None):
    """Use the selected saved RGB arrays, never inventory image dimensions."""
    selected=[key for key in keys if 'image' in key]
    if not selected or any(not key.endswith('_image') for key in selected):
        raise ValueError('Image evaluation requires explicit saved <camera>_image keys')
    names=[key[:-6] for key in selected]
    shapes=[]
    for name in demos if demos is not None else file['data']:
        demo=file['data'][name]
        current=[]
        for key in selected:
            shape=demo['obs'][key].shape
            if len(shape)!=4 or shape[-1]!=3:raise ValueError('Saved Robomimic cameras must be HWC RGB')
            current.append(tuple(shape[1:]))
        if shapes and shapes!=current:raise ValueError('Saved camera shapes differ across demonstrations')
        shapes=current
    if not shapes:raise ValueError('No saved images available for camera validation')
    expected=dict(camera_names=names,camera_heights=[shape[0] for shape in shapes],camera_widths=[shape[1] for shape in shapes])
    for key,value in dict(camera_names=camera_names,camera_heights=camera_heights,camera_widths=camera_widths).items():
        if value is None:continue
        observed=np.asarray([value] if isinstance(value,str) else value)
        if key!='camera_names':observed=np.broadcast_to(observed,(len(names),))
        if not np.array_equal(observed,np.asarray(expected[key])):
            raise ValueError(f'Evaluation {key} conflicts with saved training images')
    return expected


class RobomimicEval:
    def __init__(self,spec,*,dataset_path,observation_keys=None,render_size=256,terminate_on_success=False,action_key="actions",
                 camera_names=None,camera_heights=None,camera_widths=None,training_demos=None,**kwargs):
        import h5py
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils
        self.spec=spec;self.keys=observation_keys or spec["observation_keys"]
        self.image=spec["modality"]=="image";self.terminate_on_success=terminate_on_success
        with h5py.File(dataset_path,"r") as file:
            self.env_args=json.loads(file["data"].attrs["env_args"])
            if action_key not in next(iter(file["data"].values())):raise ValueError("Selected saved action representation is absent from the dataset")
            camera_options=_robomimic_camera_options(file,self.keys,demos=training_demos,camera_names=camera_names,
                camera_heights=camera_heights,camera_widths=camera_widths) if self.image else None
        self.action_key=action_key
        if action_key not in ("actions","actions_abs"):raise ValueError("Unknown action representation")
        if action_key=="actions_abs":
            controllers=self.env_args["env_kwargs"]["controller_configs"]
            parts=controllers.get("body_parts",{"arm":controllers})
            for part in parts.values():
                if part.get("type")!="OSC_POSE":raise ValueError("Absolute action evaluation currently requires the declared OSC_POSE controller")
                # robosuite1.5 uses input_type; old control_delta alone is ignored.
                part.update(control_delta=False,input_type="absolute")
        if self.env_args.get("type")==3:raise RuntimeError("Recorded real-robot data cannot supply a simulation policy rollout")
        rgb=[k for k in self.keys if "image" in k];low=[k for k in self.keys if k not in rgb]
        ObsUtils.initialize_obs_utils_with_obs_specs({"obs":{"low_dim":low,"rgb":rgb}})
        if self.image:self.env_args["env_kwargs"].update(camera_options)
        self.env=EnvUtils.create_env_from_metadata(self.env_args,render=False,render_offscreen=True,use_image_obs=self.image)
        self.elapsed=0
        from gymnasium.spaces import Box
        # Use the loaded controller's real command bounds, never a guessed Box.
        action_low,action_high=self.env.env.action_spec
        self.action_space=Box(np.asarray(action_low,dtype=np.float32),np.asarray(action_high,dtype=np.float32),dtype=np.float32)
        if action_key=="actions_abs":
            if self.env.action_dimension%7:raise ValueError("Unexpected absolute OSC_POSE arm/gripper action dimension")
            low=np.full(self.env.action_dimension,-np.inf,np.float32);high=-low
            low[6::7]=-1;high[6::7]=1;self.action_space=Box(low,high,dtype=np.float32)
    def _obs(self,obs):
        selected={key:np.asarray(obs[key]) for key in self.keys}
        if self.image:
            # EnvRobosuite may process RGB to CHW float; restore the common raw
            # uint8 HWC contract without exposing simulator/object state.
            for key,value in selected.items():
                if "image" in key:
                    if value.ndim==3 and value.shape[0] in (1,3,4):value=value.transpose(1,2,0)
                    if value.dtype!=np.uint8:value=np.rint(np.clip(value,0,1)*255).astype(np.uint8)
                    selected[key]=value
            return policy_observation(selected)
        return np.concatenate([v.reshape(-1) for v in selected.values()]).astype(np.float32)
    def reset(self,seed=None,options=None):
        if seed is not None:
            np.random.seed(seed)
            self.env.env.seed=int(seed);self.env.env.rng=np.random.default_rng(seed)
        self.elapsed=0
        return self._obs(self.env.reset()),{}
    def step(self,action):
        obs,reward,done,info=self.env.step(action);self.elapsed+=1
        success=bool(self.env.is_success().get("task",False));info=dict(info,success=float(success))
        terminal=bool(done or self.terminate_on_success and success)
        return self._obs(obs),float(reward),terminal,self.elapsed>=self.spec["evaluation_horizon"] and not terminal,info
    def render(self,**kwargs):return self.env.render(mode="rgb_array",height=kwargs.get("height",256),width=kwargs.get("width",256),camera_name=kwargs.get("camera_name",(self.spec.get("camera_names") or ["agentview"])[0]))
    def close(self):
        if hasattr(self.env,"close"):self.env.close()


def main():
    protocol=os.fdopen(os.dup(sys.stdout.fileno()),"w",buffering=1)
    # Also redirect C libraries / child simulators, which bypass Python stdout.
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    env=None;rng_scopes={};next_rng_token=0
    # Backends frequently print warnings to stdout. Keep the RPC stream pure.
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                request=decode(json.loads(line));operation=request["operation"]
                if operation=="initialize":
                    spec=request["spec"];kwargs=request["kwargs"]
                    if spec["benchmark"]=="robomimic":env=RobomimicEval(spec,**kwargs)
                    elif spec["benchmark"]=="ogbench":
                        import ogbench
                        version=importlib.metadata.version("ogbench")
                        if version!="1.1.0":raise RuntimeError(f"Native worker requires OGBench1.1.0, got {version}")
                        kwargs.pop("required_version",None);frames=kwargs.pop("frame_stack",1)
                        env=ogbench.make_env_and_datasets(spec["api_name"],env_only=True,**kwargs)
                        if spec["protocol"].startswith("goal_conditioned") or frames>1 or spec["modality"]=="image":
                            from .ogbench import ObservationWrapper
                            env=ObservationWrapper(env,spec,frames)
                    else:
                        import gym
                        importlib.import_module("d4rl."+spec["backend"])
                        if spec["backend"]=="flow":kwargs["render"]=False
                        env=gym.make(spec["environment"],**kwargs)
                    action=env.action_space
                    action_info={"kind":"discrete","n":action.n} if hasattr(action,"n") else {"kind":"continuous","low":action.low.tolist(),"high":action.high.tolist()}
                    versions={name:importlib.metadata.version(name) for name in ("numpy",) }
                    for name in ("gym","mujoco-py","mujoco","robosuite","robomimic","pybullet","ogbench","sumolib"):
                        try:versions[name]=importlib.metadata.version(name)
                        except importlib.metadata.PackageNotFoundError:pass
                    result={"action_space":action_info,"runtime":versions}
                elif operation=="begin_evaluation_rng":
                    if env is None:raise RuntimeError('Initialize the simulator before its evaluation RNG scope')
                    from ..evaluate import _isolated_evaluation_rng
                    scope=_isolated_evaluation_rng(env,request['seed'],None)
                    scope.__enter__();next_rng_token+=1;rng_scopes[next_rng_token]=scope
                    result=next_rng_token
                elif operation=="end_evaluation_rng":
                    token=request['token']
                    if not rng_scopes or token!=next(reversed(rng_scopes)):
                        raise ValueError('Evaluation RNG scopes must close once in reverse order')
                    rng_scopes.pop(token).__exit__(None,None,None);result=None
                elif operation=="reset":
                    if isinstance(env,RobomimicEval):result=env.reset(request["seed"],request["options"])
                    elif spec["benchmark"]=="ogbench":result=env.reset(seed=request["seed"],options=request["options"])
                    else:
                        if request["seed"] is not None:env.seed(request["seed"])
                        observation=env.reset();result=(observation,{})
                elif operation=="step":
                    result=env.step(request["action"])
                    if len(result)==4:
                        obs,reward,done,info=result;truncated=bool(info.get("TimeLimit.truncated",False))
                        result=(obs,float(reward),bool(done and not truncated),truncated,info)
                elif operation=="pointmaze_snapshot":
                    if spec["benchmark"]!="ogbench" or not spec["api_name"].startswith("pointmaze-"):
                        raise ValueError("Spatial snapshot is only defined for OGBench pointmaze")
                    from .pointmaze import pointmaze_snapshot
                    result=pointmaze_snapshot(env)
                elif operation=="preprocess_labels":
                    if spec["benchmark"]!="ogbench":raise ValueError("Only pinned OGBench source preprocessing is defined")
                    from ogbench.relabel_utils import relabel_dataset,add_oracle_reps
                    from .ogbench import ObservationWrapper
                    source_env=env.env if isinstance(env,ObservationWrapper) else env
                    batch=request["batch"]
                    if spec["protocol"]=="reward_single_task":relabel_dataset(spec["environment"],source_env,batch)
                    else:add_oracle_reps(spec["environment"],source_env,batch)
                    result={key:batch[key] for key in ("rewards","masks","oracle_reps") if key in batch}
                elif operation=="render":
                    options=request["kwargs"]
                    if isinstance(env,RobomimicEval):result=env.render(**options)
                    elif spec["benchmark"]=="ogbench":result=env.render()
                    else:
                        if spec["backend"] in ("gym_bullet","pointmaze_bullet","gym_minigrid"):
                            result=env.render(mode="rgb_array")
                        elif spec["backend"]=="flow":
                            # Actual SUMO lane/vehicle state; a declared schematic
                            # fallback because pinned Pyglet crashes on headless Mesa.
                            from matplotlib.figure import Figure
                            from matplotlib.backends.backend_agg import FigureCanvasAgg
                            flow=env.unwrapped;fig=Figure(figsize=(options.get("width",640)/100,options.get("height",480)/100),dpi=100)
                            canvas=FigureCanvasAgg(fig);ax=fig.add_subplot(111)
                            for lane in flow.k.kernel_api.lane.getIDList():
                                shape=np.asarray(flow.k.kernel_api.lane.getShape(lane))
                                ax.plot(shape[:,0],shape[:,1],color="#ccd1d5",linewidth=6)
                            for identifiers,color in ((flow.k.vehicle.get_human_ids(),"#5c9a75"),(flow.k.vehicle.get_rl_ids(),"#bf3047")):
                                positions=np.asarray([flow.k.vehicle.get_orientation(identifier)[:2] for identifier in identifiers])
                                if len(positions):ax.scatter(positions[:,0],positions[:,1],c=color,s=18)
                            ax.set_aspect("equal");ax.set_title("SUMO live positions (schematic)");ax.set_xlabel("world x");ax.set_ylabel("world y")
                            fig.tight_layout();canvas.draw();result=np.asarray(canvas.buffer_rgba())[...,:3].copy()
                        elif spec["backend"]=="kitchen":
                            from dm_control.mujoco import engine
                            camera=engine.MovableCamera(env.unwrapped.sim,options.get("height",480),options.get("width",640))
                            camera.set_pose(distance=2.2,lookat=[-0.2,.5,2.],azimuth=70,elevation=-35)
                            result=camera.render()
                        elif spec["backend"]=="hand_manipulation_suite":
                            # MJRL render is an empty stub. Use its actual MuJoCo
                            # simulation offscreen renderer; no dynamics change.
                            result=env.unwrapped.sim.render(width=options.get("width",640),height=options.get("height",480))[::-1].copy()
                        else:result=env.render(mode="rgb_array",**options)
                        result=np.asarray(result)
                        if result.ndim!=3 or result.shape[-1] not in (3,4):raise RuntimeError("Backend did not return an actual RGB render")
                elif operation=="close":
                    while rng_scopes:rng_scopes.pop(next(reversed(rng_scopes))).__exit__(None,None,None)
                    if env is not None:
                        if spec["backend"]=="flow":
                            if getattr(env.unwrapped,"renderer",None) is not None:env.unwrapped.renderer.close()
                            env.unwrapped.terminate()
                        else:env.close()
                    result=None
                else:raise ValueError(operation)
                message={"result":result}
            except BaseException as error:
                traceback.print_exc(file=sys.stderr);message={"error":f"{type(error).__name__}: {error}"}
            protocol.write(json.dumps(encode(message))+"\n");protocol.flush()
            if request.get("operation")=="close":break


if __name__=="__main__":main()
