"""Thin isolated legacy/Robomimic evaluation process; never a training callback."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile
import numpy as np
from .inventory import ROOT,resolve


def encode(value):
    if isinstance(value,np.ndarray):return {"__array__":base64.b64encode(value.tobytes()).decode(),"dtype":str(value.dtype),"shape":list(value.shape)}
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [encode(v) for v in value]
    return value


def decode(value):
    if isinstance(value,dict) and "__array__" in value:return np.frombuffer(base64.b64decode(value["__array__"]),dtype=value["dtype"]).reshape(value["shape"]).copy()
    if isinstance(value,dict):return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


class ProcessEnv:
    def __init__(self,spec,*,interpreter=None,timeout=120,log_path=None,**kwargs):
        spec=resolve(spec)
        if spec["backend"]=="real_robot":raise RuntimeError("Live real-robot evaluation requires hardware; recorded playback is not a policy rollout")
        backend="robomimic" if spec["benchmark"]=="robomimic" else "ogbench110" if spec["benchmark"]=="ogbench" else "legacy"
        prefix=Path(os.environ.get({"robomimic":"DOUBLEMDP_ROBOMIMIC_ENV","legacy":"DOUBLEMDP_LEGACY_ENV","ogbench110":"DOUBLEMDP_OGBENCH110_ENV"}[backend],
            str(Path.home()/"miniforge3/envs"/f"doublemdp-{backend}")))
        interpreter=str(interpreter or prefix/"bin/python")
        if not Path(interpreter).exists():raise FileNotFoundError(f"Isolated runtime unavailable: {interpreter}")
        self.timeout=timeout;self.spec=spec;self.evaluation_interactions=0
        if log_path is None:
            fd,log_path=tempfile.mkstemp(prefix=f"doublemdp_{backend}_",suffix=".log");os.close(fd)
        self.log_path=Path(log_path)
        self.log=self.log_path.open("w")
        env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="";env["OMP_NUM_THREADS"]="1"
        env["PYTHONPATH"]=str(ROOT)+os.pathsep+str(ROOT/"third_party"/{"robomimic":"robomimic","legacy":"d4rl","ogbench110":"ogbench110"}[backend])
        env["D4RL_SUPPRESS_IMPORT_ERROR"]="1"
        if spec["backend"]=="carla":
            api=os.environ.get("DOUBLEMDP_CARLA_PYTHONAPI")
            if not api or any(not Path(path).exists() for path in api.split(os.pathsep)):
                raise RuntimeError("CARLA0.9.8 server/assets and matching PythonAPI required; set DOUBLEMDP_CARLA_PYTHONAPI to its explicit path list")
            env["PYTHONPATH"]=api+os.pathsep+env["PYTHONPATH"]
        env["PATH"]=str(prefix/"bin")+os.pathsep+env.get("PATH","")
        if backend=="legacy":env["PYTHONPATH"]+=os.pathsep+str(ROOT/"third_party/flow")
        if backend in ("robomimic","ogbench110"):
            env["MUJOCO_GL"]=os.environ.get("DOUBLEMDP_ROBOMIMIC_GL","osmesa")
            env["LD_LIBRARY_PATH"]=str(prefix/"lib")+os.pathsep+env.get("LD_LIBRARY_PATH","")
            if env["MUJOCO_GL"]=="osmesa":env["PYOPENGL_PLATFORM"]="osmesa"
            else:env["MUJOCO_EGL_DEVICE_ID"]=os.environ.get("MUJOCO_EGL_DEVICE_ID","0")
        if backend=="legacy":
            runtime=Path(os.environ.get("DOUBLEMDP_OUTPUTS",str(Path.home()/"doublemdp_outputs")))/"runtime/mujoco210"
            env["MUJOCO_PY_MUJOCO_PATH"]=str(runtime)
            env["CPATH"]=str(prefix/"include")+os.pathsep+env.get("CPATH","")
            env["LD_LIBRARY_PATH"]=str(runtime/"bin")+":/usr/lib/nvidia:/usr/lib/x86_64-linux-gnu:"+env.get("LD_LIBRARY_PATH","")
        command=[interpreter,"-m","doublemdp.benchmarks.worker"]
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env,start_new_session=True)
        try:
            info=self._request("initialize",spec=spec,kwargs=kwargs)
            self.runtime=info["runtime"]
            from gymnasium.spaces import Box,Discrete
            action=info["action_space"]
            self.action_space=Discrete(action["n"]) if action["kind"]=="discrete" else Box(np.array(action["low"],np.float32),np.array(action["high"],np.float32))
        except BaseException:
            self.close();raise
    def _request(self,operation,**kwargs):
        if self.process.poll() is not None:raise RuntimeError(f"Evaluation worker exited; inspect {self.log_path}")
        self.process.stdin.write(json.dumps(encode({"operation":operation,**kwargs}))+"\n");self.process.stdin.flush()
        ready,_,_=select.select([self.process.stdout],[],[],self.timeout)
        if not ready:raise TimeoutError(f"Evaluation worker timeout; inspect {self.log_path}")
        line=self.process.stdout.readline()
        if not line:raise RuntimeError(f"Evaluation worker closed protocol stream; inspect {self.log_path}")
        try:result=decode(json.loads(line))
        except json.JSONDecodeError:
            self.log.write("Unexpected worker stdout: "+repr(line)+"\n");self.log.flush()
            raise RuntimeError(f"Evaluation worker protocol error; inspect {self.log_path}")
        if "error" in result:raise RuntimeError(f"{result['error']}; runtime log: {self.log_path}")
        return result["result"]
    def reset(self,*,seed=None,options=None):return tuple(self._request("reset",seed=seed,options=options))
    def begin_evaluation_rng(self,seed):
        """Isolate simulator-side RNGs as well as this process's policy tape."""
        return self._request("begin_evaluation_rng",seed=int(seed))
    def end_evaluation_rng(self,token):
        # A terminated worker has no surviving RNG state to restore.
        if self.process.poll() is None:self._request("end_evaluation_rng",token=token)
    def step(self,action):
        result=self._request("step",action=np.asarray(action));self.evaluation_interactions+=1;return tuple(result)
    def render(self,**kwargs):return self._request("render",kwargs=kwargs)
    def preprocess_labels(self,batch):return self._request("preprocess_labels",batch=batch)
    def pointmaze_snapshot(self):
        """Read actual native-runtime geometry without changing simulator state."""
        return self._request("pointmaze_snapshot")
    def close(self):
        if hasattr(self,"process") and self.process.poll() is None:
            try:
                self.timeout=min(self.timeout,2)
                self._request("close")
            except Exception:pass
            import signal
            try:os.killpg(self.process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                self.process.wait()
        if hasattr(self,"log"):self.log.close()


def normalized_score(spec,raw_return):
    spec=resolve(spec);low,high=spec.get("ref_min_score"),spec.get("ref_max_score")
    if low is None or high is None:return None
    return 100*(float(raw_return)-low)/(high-low)
