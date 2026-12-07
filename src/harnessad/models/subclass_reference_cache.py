from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import uuid

from harnessad.core.common import FrozenCodeChanged
from harnessad.models.gpu_reference_search import GPUReferenceSearch, GIB

PROTOCOL = 'subclass_gpu_ram_reference_cache_v1'

def resolve_host_cache_budget(available_bytes, maximum_bytes=32*GIB, reserve_bytes=8*GIB):
    for name, value in (('available_bytes', available_bytes), ('maximum_bytes', maximum_bytes), ('reserve_bytes', reserve_bytes)):
        if type(value) is not int or value < (0 if name != 'reserve_bytes' else 1):
            raise ValueError(name+' must be an integer byte count')
    if maximum_bytes == 0:
        return 0
    if available_bytes <= reserve_bytes:
        raise MemoryError('Insufficient host memory after preserving reference-cache reserve')
    return min(maximum_bytes, available_bytes-reserve_bytes)

def host_memory_headroom(proc=Path('/proc/meminfo'), cgroup=Path('/sys/fs/cgroup'), membership=Path('/proc/self/cgroup')):
    fields={line.split(':',1)[0]:line.split(':',1)[1].strip().split() for line in Path(proc).read_text().splitlines() if ':' in line}
    entry=fields.get('MemAvailable')
    if not entry or len(entry)!=2 or entry[1]!='kB':
        raise RuntimeError('Host MemAvailable is unavailable')
    available=int(entry[0])*1024
    if available<0:raise RuntimeError('Invalid host memory availability')
    root=Path(cgroup).resolve();locations={root,root/'memory'}
    if Path(membership).is_file():
        for line in Path(membership).read_text().splitlines():
            _,controllers,path=line.split(':',2)
            if controllers and 'memory' not in controllers.split(','):continue
            mount=root/'memory' if controllers else root
            current=(mount/path.lstrip('/')).resolve()
            if not current.is_relative_to(mount):raise RuntimeError('Invalid cgroup membership path')
            if not current.is_dir():raise RuntimeError('Cannot resolve current memory cgroup membership')
            locations.add(current)
            locations.update(p for p in current.parents if p.is_relative_to(mount))
    limits=[]
    for location in sorted(locations):
        for limit,current in ((location/'memory.max',location/'memory.current'),
                              (location/'memory.limit_in_bytes',location/'memory.usage_in_bytes')):
            if not limit.is_file():continue
            raw=limit.read_text().strip()
            if raw=='max':continue
            maximum=int(raw);used=int(current.read_text().strip())
            if maximum<=0 or used<0:raise RuntimeError('Invalid cgroup memory limits')
            limits.append(max(0,maximum-used))
    return dict(host_available_bytes=available,cgroup_remaining_bytes=min(limits) if limits else None,
        available_bytes=min([available]+limits))

@dataclass(frozen=True)
class SubclassScope:
    engine_id: str
    generation: int
    campaign_id: str
    subclass_id: str
    manifest_identity: str

class SubclassReferenceCache:
    def __init__(self, engine, *, resource_config=None, memory_reader=host_memory_headroom):
        self._engine=engine;self._config=deepcopy(resource_config);self._memory_reader=memory_reader
        self._engine_id=uuid.uuid4().hex;self._generation=0;self._scope=None
        self._work=threading.RLock();self._gate=threading.Lock();self._transition=threading.Lock()
        self._pending=False;self._transition_error=None;self._last_closed=None;self._last_end=None
        self._clean=not (engine.cached_bytes or engine.cpu_cached_bytes);self._clear_count=0
        self._resource_plan={}

    @classmethod
    def from_profile(cls, profile, *, memory_reader=host_memory_headroom):
        profile=deepcopy(profile)
        required={'protocol','physical_gpu_index','device','max_cache_bytes','reserve_bytes','max_cpu_cache_bytes',
            'cpu_reserve_bytes','query_block','reference_block','precision','tf32','approximate_search',
            'allocation','activation','residency','clear_on_subclass_change','scope_required'}
        if (not isinstance(profile,dict) or set(profile)!=required or profile['protocol']!=PROTOCOL or
                profile['precision']!='float32' or profile['tf32'] is not False or profile['approximate_search'] is not False or
                profile['residency']!='subclass_pinned' or profile['clear_on_subclass_change'] is not True or
                profile['scope_required'] is not True or profile['allocation']!='on_demand_gpu_then_ram' or
                type(profile['physical_gpu_index']) is not int or profile['physical_gpu_index']<0 or
                type(profile['reference_block']) is not int or profile['reference_block']<1):
            raise ValueError('Invalid subclass reference cache profile')
        headroom=memory_reader();host_budget=resolve_host_cache_budget(headroom['available_bytes'],profile['max_cpu_cache_bytes'],profile['cpu_reserve_bytes'])
        engine=GPUReferenceSearch.for_dedicated_gpu(device=profile['device'],max_cache_bytes=profile['max_cache_bytes'],
            reserve_bytes=profile['reserve_bytes'], query_block=profile['query_block'], cpu_cache_bytes=host_budget,
            residency='subclass_pinned', adaptive=True)
        result=cls(engine,resource_config=profile,memory_reader=memory_reader)
        result._resource_plan=dict(gpu=deepcopy(engine.allocation_plan),host=dict(headroom,cache_budget_bytes=host_budget))
        return result

    def _refresh(self):
        if self._config is None:return
        profile=self._config;engine=self._engine
        if engine.allocation_plan is not None and engine.device.type=='cuda':
            free,total=engine.torch.cuda.mem_get_info(engine.device)
            engine.allocation_plan.update(free_bytes_at_creation=free,total_bytes=total)
        headroom=self._memory_reader()
        engine.cpu_cache_budget=resolve_host_cache_budget(headroom['available_bytes'],profile['max_cpu_cache_bytes'],profile['cpu_reserve_bytes'])
        if engine.allocation_plan is not None:engine.allocation_plan['cpu_cache_budget_bytes']=engine.cpu_cache_budget
        self._resource_plan=dict(gpu=deepcopy(engine.allocation_plan),host=dict(headroom,cache_budget_bytes=engine.cpu_cache_budget))

    def _clear(self):
        if self._clean:return dict(gpu_bytes=0,cpu_bytes=0,reused_empty=True)
        receipt=self._engine.clear(release_cuda=True)
        self._clear_count+=1;self._clean=True
        return receipt

    def _check(self, scope):
        if self._pending or not isinstance(scope,SubclassScope) or scope!=self._scope:
            raise FrozenCodeChanged('Reference cache subclass scope is closed, transitioning, or stale')

    def begin_subclass(self, subclass_id, *, campaign_id, manifest_identity):
        for value in (subclass_id,campaign_id,manifest_identity):
            if not isinstance(value,str) or not value.strip():raise ValueError('A frozen host subclass scope is required')
        key=(campaign_id,subclass_id,manifest_identity)
        with self._transition:
            with self._gate:
                if not self._pending and self._scope and (self._scope.campaign_id,self._scope.subclass_id,self._scope.manifest_identity)==key:
                    return self._scope
                self._pending=True
            try:
                with self._work:
                    self._clear();self._refresh()
                    with self._gate:
                        self._generation+=1
                        self._scope=SubclassScope(self._engine_id,self._generation,*key)
                        self._pending=False;self._transition_error=None
                        return self._scope
            except BaseException as exc:
                with self._gate:self._scope=None;self._transition_error=type(exc).__name__
                raise

    def nearest(self, query, shards, *, scope, block=None, on_progress=None):
        with self._gate:self._check(scope)
        with self._work:
            with self._gate:self._check(scope)
            self._clean=False
            reference_block = block if block is not None else (self._config or {}).get('reference_block', 2048)
            if on_progress is None:
                return self._engine.nearest(query, shards, reference_block)
            return self._engine.nearest(query, shards, reference_block, on_progress=on_progress)

    def end_subclass(self, scope):
        with self._transition:
            with self._gate:
                if self._scope is None and not self._pending and self._last_end is not None and scope==self._last_closed:
                    return dict(deepcopy(self._last_end),reused=True)
                self._check(scope);self._pending=True
            try:
                with self._work:
                    cleared=self._clear()
                    receipt=dict(scope=asdict(scope),cleared=cleared,clear_count=self._clear_count)
                    with self._gate:
                        self._scope=None;self._generation+=1;self._last_closed=scope;self._last_end=receipt
                        self._pending=False;self._transition_error=None
                    return deepcopy(receipt)
            except BaseException as exc:
                with self._gate:self._scope=None;self._transition_error=type(exc).__name__
                raise

    @property
    def transitioning(self):
        with self._gate:return self._pending

    def status(self):
        with self._work,self._gate:
            return dict(scope=asdict(self._scope) if self._scope else None,generation=self._generation,
                transitioning=self._pending,transition_error=self._transition_error,clear_count=self._clear_count,
                gpu_cached_bytes=self._engine.cached_bytes,cpu_cached_bytes=self._engine.cpu_cached_bytes,
                gpu_cache_budget_bytes=self._engine.cache_budget,cpu_cache_budget_bytes=self._engine.cpu_cache_budget,
                resources=deepcopy(self._resource_plan),last_search=deepcopy(self._engine.stats))
