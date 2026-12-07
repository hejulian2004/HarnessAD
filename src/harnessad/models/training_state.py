from collections import Counter
from copy import deepcopy
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import random
import signal
import tempfile
import threading
import uuid
import numpy as np
from harnessad.core.common import digest, immutable_json, read_json, sha, write_json

VERSION = "regional_training_state_v1"

def validate_recipe(recipe):
    for field,default in (("steps",None),("capacity",None),("crop_size",128),("checkpoint_interval",25)):
        value=recipe.get(field,default)
        if type(value) is not int or value < 1:
            raise ValueError("Training "+field+" must be a positive integer")
    rate=recipe.get("learning_rate")
    if type(rate) not in (int,float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Training learning_rate must be positive and finite")
    if type(recipe.get("seed",42)) is not int or not 0<=recipe.get("seed",42)<2**32:
        raise ValueError("Training seed must be an integer in [0, 2**32)")
    if recipe.get("feature_mode","clean_crop") not in ("clean_crop","original"):
        raise ValueError("Unsupported regional feature mode")
    if "post_training_validation" in recipe and (type(recipe["post_training_validation"]) is not int or recipe["post_training_validation"]!=1):
        raise ValueError("Training export verification cannot be disabled")
    if recipe.get("sampling","balanced_source_category_object_crop_v1")!="balanced_source_category_object_crop_v1":
        raise ValueError("Unsupported training sampler")
    device=recipe.get("device","cuda:0")
    if not isinstance(device,str) or not device or (device!="cpu" and
            not (device=="cuda" or device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("Training requires an explicit CPU or CUDA device")
    return recipe

class BalancedSampler:
    def __init__(self, origins, seed=42):
        if not origins:raise ValueError("Cannot sample an empty crop list")
        self.identity=digest(origins);self.groups={}
        for index,row in enumerate(origins):
            group=self.groups.setdefault(row["source"],{}).setdefault(row["category"],{})
            group.setdefault(row["object_id"],[]).append(index)
        self.rng=np.random.default_rng(seed);self.pending=[];self.counts=Counter()

    def next(self):
        if not self.pending:self.pending=list(self.rng.permutation(sorted(self.groups)))
        source=self.pending.pop();categories=self.groups[source]
        category=sorted(categories)[int(self.rng.integers(len(categories)))]
        objects=categories[category];object_id=sorted(objects)[int(self.rng.integers(len(objects)))]
        crops=objects[object_id];index=crops[int(self.rng.integers(len(crops)))]
        self.counts[(source,category,object_id)]+=1
        return index

    def state_dict(self):
        return dict(identity=self.identity,rng=deepcopy(self.rng.bit_generator.state),
                    pending=list(self.pending),counts=[[list(k),v] for k,v in sorted(self.counts.items())])

    def load_state_dict(self,state):
        if set(state['pending']) - set(self.groups):
            raise ValueError("Training sampler/data identity changed")
        self.rng.bit_generator.state=state["rng"];self.pending=list(state["pending"])
        self.counts=Counter({tuple(k):v for k,v in state["counts"]})

    def coverage(self):
        return dict(by_source={s:sum(n for (source,_,_),n in self.counts.items() if source==s)
                               for s in sorted(self.groups)},
                    by_object=[dict(source=s,category=c,object_id=o,updates=n)
                               for (s,c,o),n in sorted(self.counts.items())])

class Checkpoints:
    def __init__(self,output,request):
        self.output=Path(output);self.binding=digest(request);self.pointer=self.output/"checkpoint.json"

    def verify(self):
        receipt=read_json(self.pointer)
        if receipt.get("version")!=VERSION or receipt.get("request")!=self.binding:
            raise ValueError("Training checkpoint request identity changed")
        path=(self.output/receipt["file"]).resolve()
        if not path.is_relative_to((self.output / 'checkpoints').resolve()):
            raise ValueError("Training checkpoint is outside its job or corrupt")
        return path,receipt

    def load(self):
        import torch
        path,receipt=self.verify()
        value=torch.load(path,map_location="cpu",weights_only=False)
        if value.get("request")!=self.binding or value.get("version")!=VERSION or value.get("step")!=receipt["step"]:
            raise ValueError("Training checkpoint payload identity changed")
        return value

    def save(self,step,**state):
        import torch
        folder=self.output/"checkpoints";folder.mkdir(parents=True,exist_ok=True)
        path=folder/(str(step)+"_"+uuid.uuid4().hex+".pt")
        payload=dict(state,version=VERSION,request=self.binding,step=step)
        atomic_torch_save(payload,path)
        write_json(self.pointer,dict(version=VERSION,request=self.binding,step=step,
                    file=str(path.relative_to(self.output)),sha256=sha(path)))

def atomic_torch_save(value,path):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".checkpoint-")
    try:
        with os.fdopen(fd,"wb") as stream:
            torch.save(value,stream);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()

def random_state(device="cpu"):
    import torch
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=dict(device=str(device),state=torch.cuda.get_rng_state(device)) if str(device).startswith("cuda") else None)

def restore_random(state):
    import torch
    random.setstate(state["python"]);np.random.set_state(state["numpy"]);torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:torch.cuda.set_rng_state(state["cuda"]["state"],device=state["cuda"]["device"])

class TrainingInterrupted(RuntimeError):pass

@contextmanager
def termination_flag():
    flag={"requested":False};old={}
    if threading.current_thread() is threading.main_thread():
        def stop(signum,frame):flag["requested"]=True
        for signum in (signal.SIGTERM,signal.SIGINT):old[signum]=signal.signal(signum,stop)
    try:yield flag
    finally:
        for signum,handler in old.items():signal.signal(signum,handler)

@contextmanager
def worker_lock(output):
    path=Path(output)/"worker.lock";path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def begin_attempt(output,request,resume):
    folder=Path(output)/"attempts";folder.mkdir(parents=True,exist_ok=True)
    value=dict(version=VERSION,id=uuid.uuid4().hex,request=digest(request),resume=bool(resume),pid=os.getpid())
    immutable_json(folder/(value["id"]+".json"),value)
    return value

def balanced_reference_indices(origins, crops, capacity, seed=42):
    buckets={}
    for index,crop in enumerate(origins):buckets.setdefault(int(crop),[]).append(index)
    keys=sorted(buckets);sampler=BalancedSampler([crops[k] for k in keys],seed)
    selected=[]
    while buckets and len(selected)<capacity:
        local=sampler.next();crop=keys[local];bucket=buckets[crop]
        selected.append(bucket.pop(int(sampler.rng.integers(len(bucket)))))
        if not bucket:
            del buckets[crop]
            row=crops[crop];categories=sampler.groups[row['source']];objects=categories[row['category']]
            available=objects[row['object_id']];available.remove(local)
            if not available:del objects[row['object_id']]
            if not objects:del categories[row['category']]
            if not categories:
                del sampler.groups[row['source']]
                sampler.pending=[s for s in sampler.pending if s in sampler.groups]
    return np.asarray(selected,dtype=np.int64)
