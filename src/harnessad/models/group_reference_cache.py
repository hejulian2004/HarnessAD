from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import threading
import time
import uuid

from harnessad.core.common import FrozenCodeChanged, digest
from harnessad.models.gpu_reference_search import GPUReferenceSearch
from harnessad.models.subclass_reference_cache import host_memory_headroom, resolve_host_cache_budget

PROTOCOL = 'group_gpu_ram_reference_cache_v1'

def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be a nonempty frozen identity')
    return value

def members_value(members):
    if not isinstance(members, (list, tuple)) or not members:
        raise ValueError('A cache group needs at least one registered child')
    result = []
    for member in members:
        if not isinstance(member, dict) or set(member) != {'subclass_id', 'manifest_identity'}:
            raise ValueError('Invalid cache group member')
        result.append({name: _text(member[name], name) for name in ('subclass_id', 'manifest_identity')})
    if len({value['subclass_id'] for value in result}) != len(result):
        raise ValueError('Cache group child IDs must be unique')
    return result

@dataclass(frozen=True)
class GroupScope:
    engine_id: str
    generation: int
    campaign_id: str
    group_id: str
    group_identity: str

@dataclass(frozen=True)
class ChildScope(GroupScope):
    subclass_id: str
    manifest_identity: str

class GroupReferenceCache:
    def __init__(self, engine_factory, resource_resolver, *, max_pending_searches=64, reference_block=2048, read_concurrency=32):
        if type(max_pending_searches) is not int or max_pending_searches < 1:
            raise ValueError('A positive bounded FIFO size is required')
        if type(reference_block) is not int or reference_block < 1:
            raise ValueError('A positive reference block is required')
        if type(read_concurrency) is not int or read_concurrency < 1:
            raise ValueError("Read concurrency must be positive")
        self._read_concurrency = read_concurrency
        self._engine_factory = engine_factory
        self._resource_resolver = resource_resolver
        self._max_pending = max_pending_searches
        self._reference_block = reference_block
        self._engine_id = uuid.uuid4().hex
        self._generation = 0
        self._group = None
        self._members = []
        self._children = {}
        self._engines = {}
        self._sealed = set()
        self._seal_receipts = {}
        self._last_search = {}
        self._resources = {}
        self._pending = False
        self._transition_error = None
        self._dirty = False
        self._clear_count = 0
        self._last_closed = None
        self._last_children = {}
        self._last_end = None
        self._gate = threading.RLock()
        self._transition = threading.RLock()
        self._cv = threading.Condition()
        self._tickets = deque()
        self._active = 0
        self._writer = False
        self._next_ticket = 0
        self._peak_pending = 0

    @classmethod
    def from_profile(cls, profile, *, memory_reader=host_memory_headroom):
        profile = deepcopy(profile)
        required = {'protocol', 'physical_gpu_index', 'device', 'max_cache_bytes', 'reserve_bytes',
            'max_cpu_cache_bytes', 'cpu_reserve_bytes', 'query_block', 'reference_block', 'precision',
            'tf32', 'approximate_search', 'allocation', 'activation', 'residency', 'clear_on_group_end',
            'scope_required', 'partition', 'queue', 'max_pending_searches'}
        allowed = required | {'read_concurrency', 'reference_mirror'}
        if (not isinstance(profile, dict) or not required <= set(profile) or bool(set(profile) - allowed) or profile['protocol'] != PROTOCOL or
                profile['precision'] != 'float32' or profile['tf32'] is not False or
                profile['approximate_search'] is not False or profile['residency'] != 'group_child_pinned' or
                profile['clear_on_group_end'] is not True or profile['scope_required'] is not True or
                profile['allocation'] != 'on_demand_gpu_then_ram' or
                profile['partition'] != 'fixed_equal_by_member_count' or profile['queue'] != 'fifo' or
                type(profile['physical_gpu_index']) is not int or profile['physical_gpu_index'] < 0):
            raise ValueError('Invalid group reference cache profile')

        def resources():
            headroom = memory_reader()
            host_budget = resolve_host_cache_budget(headroom['available_bytes'], profile['max_cpu_cache_bytes'], profile['cpu_reserve_bytes'])
            probe = GPUReferenceSearch.for_dedicated_gpu(device=profile['device'], max_cache_bytes=profile['max_cache_bytes'],
                reserve_bytes=profile['reserve_bytes'], query_block=profile['query_block'],
                cpu_cache_bytes=host_budget, residency='subclass_pinned', adaptive=True)
            return dict(gpu_cache_budget_bytes=probe.cache_budget, cpu_cache_budget_bytes=host_budget,
                gpu=deepcopy(probe.allocation_plan), host=dict(headroom, cache_budget_bytes=host_budget))

        def engine(gpu_bytes, cpu_bytes):
            return GPUReferenceSearch(device=profile['device'], cache_bytes=gpu_bytes, cpu_cache_bytes=cpu_bytes,
                query_block=profile['query_block'], residency='subclass_pinned', gpu_reserve_bytes=profile['reserve_bytes'],
                reference_mirror=profile.get('reference_mirror'))

        return cls(engine, resources, max_pending_searches=profile['max_pending_searches'], reference_block=profile['reference_block'], read_concurrency=profile.get('read_concurrency',32))

    def _ticket(self, *, control=False):
        with self._cv:
            if not control and len(self._tickets) + int(self._active) >= self._max_pending:
                raise RuntimeError('Reference cache FIFO is full')
            self._next_ticket += 1
            ticket = self._next_ticket
            self._tickets.append((ticket,control))
            self._peak_pending = max(self._peak_pending, len(self._tickets) + int(self._active))
            self._cv.notify_all()
            return ticket

    def _wait(self, ticket):
        with self._cv:
            control=next(control for number,control in self._tickets if number==ticket)
            while self._writer or self._tickets[0][0]!=ticket or (control and self._active) or (not control and self._active >= self._read_concurrency):
                self._cv.wait()
            self._tickets.popleft()
            self._active+=1
            self._writer=control
            self._cv.notify_all()

    def _release(self):
        with self._cv:
            self._active-=1
            self._writer=False
            self._cv.notify_all()

    def _check_group(self, scope):
        if self._pending or not isinstance(scope, GroupScope) or isinstance(scope, ChildScope) or scope != self._group:
            raise FrozenCodeChanged('Reference cache group is closed, transitioning, or stale')

    def _check(self, scope):
        if (self._pending or not isinstance(scope, ChildScope) or
                self._children.get(scope.subclass_id) != scope or scope.subclass_id in self._sealed):
            raise FrozenCodeChanged('Reference cache child is closed, transitioning, or stale')

    def _clear(self):
        if not self._dirty:
            return dict(gpu_bytes=0, cpu_bytes=0, reused_empty=True)
        values = list(self._engines.values())
        total = dict(gpu_bytes=0, cpu_bytes=0)
        for index, engine in enumerate(values):
            result = engine.clear(release_cuda=index == len(values) - 1)
            for name in total:
                total[name] += result[name]
        self._dirty = False
        self._clear_count += 1
        return total

    def begin_group(self, group_id, *, campaign_id, group_identity, members):
        group_id = _text(group_id, 'group_id')
        campaign_id = _text(campaign_id, 'campaign_id')
        group_identity = _text(group_identity, 'group_identity')
        members = members_value(members)
        with self._transition:
            with self._gate:
                if self._group is not None and not self._pending:
                    key = (self._group.campaign_id, self._group.group_id, self._group.group_identity)
                    if key == (campaign_id, group_id, group_identity) and self._members == members:
                        return dict(group_scope=self._group, child_scopes=dict(self._children))
                    raise FrozenCodeChanged('Active cache group must be ended before another group begins')
                self._pending = True
                ticket = self._ticket(control=True)
            self._wait(ticket)
            try:
                self._clear()
                resources = deepcopy(self._resource_resolver())
                gpu = resources['gpu_cache_budget_bytes']; cpu = resources['cpu_cache_budget_bytes']
                if type(gpu) is not int or gpu < 0 or type(cpu) is not int or cpu < 0:
                    raise ValueError('Invalid shared cache byte budgets')
                size = len(members)
                engines = {m['subclass_id']: self._engine_factory(gpu // size, cpu // size) for m in members}
                with self._gate:
                    self._generation += 1
                    group = GroupScope(self._engine_id, self._generation, campaign_id, group_id, group_identity)
                    self._group = group; self._members = members; self._engines = engines
                    self._children = {m['subclass_id']: ChildScope(**asdict(group), **m) for m in members}
                    self._sealed = set(); self._seal_receipts = {}; self._last_search = {}
                    self._resources = dict(resources, member_count=size, partition='fixed_equal_by_member_count',
                        child_gpu_cache_budget_bytes=gpu // size, child_cpu_cache_budget_bytes=cpu // size)
                    self._pending = False; self._transition_error = None
                    return dict(group_scope=group, child_scopes=dict(self._children))
            except BaseException as exc:
                with self._gate:
                    self._group = None; self._children = {}; self._transition_error = type(exc).__name__
                raise
            finally:
                self._release()

    def search_with_status(self, query, shards, *, scope, block=None, on_progress=None):
        started = time.monotonic()
        with self._gate:
            self._check(scope)
            ticket = self._ticket()
            engine = self._engines[scope.subclass_id]
        self._wait(ticket)
        admitted = None

        def progress():
            nonlocal admitted
            if admitted is None:
                admitted = time.monotonic()
            if on_progress is not None:
                on_progress()

        try:
            with self._gate:
                self._dirty = True
            reference_block = self._reference_block if block is None else block
            if on_progress is None:
                admitted = time.monotonic()
                result = engine.nearest(query, shards, reference_block)
            else:
                result = engine.nearest(query, shards, reference_block, on_progress=progress)
            with self._gate:
                self._last_search[scope.subclass_id] = deepcopy(engine.stats)
                snapshot = self._status()
                snapshot['last_search'] = deepcopy(engine.stats)
            return result, snapshot, dict(queue_seconds=admitted-started, compute_seconds=time.monotonic()-admitted)
        finally:
            self._release()

    def nearest(self, query, shards, *, scope, block=None):
        return self.search_with_status(query, shards, scope=scope, block=block)[0]

    def seal_child(self, scope):
        with self._gate:
            if isinstance(scope, ChildScope) and self._children.get(scope.subclass_id) == scope and scope.subclass_id in self._sealed:
                return dict(deepcopy(self._seal_receipts[scope.subclass_id]), reused=True)
            self._check(scope)
            self._sealed.add(scope.subclass_id)
            receipt = dict(scope=asdict(scope), sealed=True, cache_retained=True)
            self._seal_receipts[scope.subclass_id] = receipt
            return deepcopy(receipt)

    def end_group(self, scope):
        with self._transition:
            with self._gate:
                if self._group is None and not self._pending and scope == self._last_closed and self._last_end is not None:
                    return dict(deepcopy(self._last_end), reused=True)
                self._check_group(scope)
                self._pending = True
                ticket = self._ticket(control=True)
            self._wait(ticket)
            try:
                cleared = self._clear()
                receipt = dict(group_scope=asdict(scope), cleared=cleared, clear_count=self._clear_count)
                with self._gate:
                    self._last_children = dict(self._children)
                    self._group = None; self._children = {}; self._engines = {}; self._sealed = set()
                    self._generation += 1; self._last_closed = scope; self._last_end = receipt
                    self._pending = False; self._transition_error = None
                return deepcopy(receipt)
            except BaseException as exc:
                with self._gate:
                    self._group = None; self._children = {}; self._transition_error = type(exc).__name__
                raise
            finally:
                self._release()

    def begin_subclass(self, subclass_id, *, campaign_id, manifest_identity):
        _text(subclass_id, 'subclass_id'); _text(campaign_id, 'campaign_id'); _text(manifest_identity, 'manifest_identity')
        with self._transition:
            with self._gate:
                current = self._group
                same = (not self._pending and current is not None and len(self._members) == 1 and
                    self._members[0] == dict(subclass_id=subclass_id, manifest_identity=manifest_identity) and current.campaign_id == campaign_id)
                if same:
                    self._check(self._children[subclass_id])
                    return self._children[subclass_id]
                if current is not None and len(self._members) != 1:
                    raise FrozenCodeChanged('Legacy begin cannot replace a multi-child group')
            if current is not None:
                self.end_group(current)
            return self.begin_group('legacy:'+subclass_id, campaign_id=campaign_id,
                group_identity=digest(dict(subclass_id=subclass_id, manifest_identity=manifest_identity)),
                members=[dict(subclass_id=subclass_id, manifest_identity=manifest_identity)])['child_scopes'][subclass_id]

    def end_subclass(self, scope):
        with self._gate:
            if len(self._members) != 1 or not isinstance(scope, ChildScope):
                raise FrozenCodeChanged('Legacy end only applies to a single-child group')
            if self._group is None and self._last_closed is not None:
                if self._last_children.get(scope.subclass_id) != scope:
                    raise FrozenCodeChanged('Legacy end child identity changed')
                group = GroupScope(**{name: getattr(scope, name) for name in GroupScope.__dataclass_fields__})
            else:
                self._check(scope); group = self._group
        return self.end_group(group)

    @property
    def transitioning(self):
        with self._gate:
            return self._pending

    def _status(self):
        with self._cv:
            queued, active = len(self._tickets), self._active
        children = {}
        for name, scope in self._children.items():
            engine = self._engines[name]
            children[name] = dict(scope=asdict(scope), sealed=name in self._sealed,
                gpu_cached_bytes=engine.cached_bytes, cpu_cached_bytes=engine.cpu_cached_bytes,
                gpu_cache_budget_bytes=engine.cache_budget, cpu_cache_budget_bytes=engine.cpu_cache_budget,
                last_search=deepcopy(self._last_search.get(name, {})))
        sole=next(iter(self._children.values())) if len(self._children)==1 else None
        return dict(group_scope=asdict(self._group) if self._group else None, children=children,
            scope=asdict(sole) if sole else None,
            generation=self._generation, transitioning=self._pending, transition_error=self._transition_error,
            clear_count=self._clear_count, gpu_cached_bytes=sum(e.cached_bytes for e in self._engines.values()),
            cpu_cached_bytes=sum(e.cpu_cached_bytes for e in self._engines.values()),
            gpu_cache_budget_bytes=self._resources.get('gpu_cache_budget_bytes', 0),
            cpu_cache_budget_bytes=self._resources.get('cpu_cache_budget_bytes', 0), resources=deepcopy(self._resources),
            queue=dict(policy='fifo', read_concurrency=self._read_concurrency, queued=queued, active=int(active), max_pending=self._max_pending, peak_pending=self._peak_pending))

    def status(self):
        with self._gate:
            return self._status()
