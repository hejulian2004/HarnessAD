from collections import Counter, OrderedDict
from pathlib import Path
import stat
from harnessad.core.managed_runtime import managed
from zipfile import BadZipFile
import threading
import time

import numpy as np

from harnessad.core.common import FrozenCodeChanged, sha
from harnessad.core.file_integrity import verify_file,IMMUTABLE_FILES

GIB = 1024**3
QUERY_RESIDENCY_BYTES = 32 * 1024**2

def resolve_cache_budget(total_bytes, free_bytes, max_cache_bytes=20*GIB, reserve_bytes=3*GIB):
    for name, value in (('total_bytes', total_bytes), ('free_bytes', free_bytes),
                        ('max_cache_bytes', max_cache_bytes), ('reserve_bytes', reserve_bytes)):
        if type(value) is not int or value < (0 if name == 'free_bytes' else 1):
            raise ValueError(name+' must be an integer byte count within its valid range')
    if free_bytes > total_bytes:
        raise ValueError('Free device memory cannot exceed total memory')
    budget = min(max_cache_bytes, free_bytes-reserve_bytes, total_bytes-reserve_bytes)
    if budget <= 0:
        raise MemoryError('Insufficient CUDA memory after preserving the reference-cache reserve')
    return budget

class GPUReferenceSearch:
    def __init__(self, device='cuda:0', cache_bytes=4*1024**3, query_block=1024,
                 cpu_cache_bytes=0, residency='lru', gpu_reserve_bytes=0, reference_mirror=None):
        import torch
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError('Reference cache bytes must be a nonnegative integer')
        if type(cpu_cache_bytes) is not int or cpu_cache_bytes < 0:
            raise ValueError('CPU reference cache bytes must be a nonnegative integer')
        if type(gpu_reserve_bytes) is not int or gpu_reserve_bytes < 0:
            raise ValueError('GPU reference reserve must be a nonnegative integer')
        if residency not in ('lru', 'subclass_pinned'):
            raise ValueError('Unknown GPU reference residency policy')
        if type(query_block) is not int or query_block < 1:
            raise ValueError('Query block must be a positive integer')
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('Only CUDA or explicitly requested CPU test execution is supported')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA exact reference search requested but CUDA is unavailable')
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision('highest')
            torch.empty(0, device=self.device)
        self.allocation_plan = None
        self.cache_budget = cache_bytes
        self.cpu_cache_budget = cpu_cache_bytes
        self.gpu_reserve_bytes = gpu_reserve_bytes
        self.residency = residency
        self.query_block = query_block
        self.reference_mirror = Path(reference_mirror) if reference_mirror is not None else None
        self.managed = managed()
        self._verified_mirrors = {}
        self.cache = OrderedDict()
        self.cached_bytes = 0
        self.peak_cached_bytes = 0
        self.cpu_cache = OrderedDict()
        self.cpu_cached_bytes = 0
        self.peak_cpu_cached_bytes = 0
        self._stats_local=threading.local()
        self._last_stats={}
        self.stats = {}
        from .read_write import ReadWriteLock
        self._lifecycle=ReadWriteLock()
        self.lock = threading.RLock()

    @property
    def stats(self):
        return getattr(self._stats_local,'value',self._last_stats)

    @stats.setter
    def stats(self,value):
        self._stats_local.value=value
        self._last_stats=value

    @classmethod
    def for_dedicated_gpu(cls, device='cuda:0', max_cache_bytes=20*GIB, reserve_bytes=3*GIB,
                          query_block=1024, cpu_cache_bytes=0, residency='lru', adaptive=False):
        import torch
        selected = torch.device(device)
        if selected.type != 'cuda':
            raise ValueError('A dedicated reference cache requires an explicit CUDA device')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA reference cache requested but CUDA is unavailable')
        torch.empty(0, device=selected)
        free_bytes, total_bytes = torch.cuda.mem_get_info(selected)
        budget = resolve_cache_budget(total_bytes, total_bytes if adaptive else free_bytes,
                                      max_cache_bytes, reserve_bytes)
        instance = cls(device=selected, cache_bytes=budget, query_block=query_block,
            cpu_cache_bytes=cpu_cache_bytes, residency=residency,
            gpu_reserve_bytes=reserve_bytes if adaptive else 0)
        instance.allocation_plan = dict(device=str(selected), total_bytes=total_bytes,
            free_bytes_at_creation=free_bytes, max_cache_bytes=max_cache_bytes,
            reserve_bytes=reserve_bytes, cache_budget_bytes=budget,
            cpu_cache_budget_bytes=cpu_cache_bytes, residency=residency,
            allocation='on_demand_lru' if residency=='lru' else 'on_demand_subclass_pinned')
        return instance

    def clear(self, *, release_cuda=False):
        if type(release_cuda) is not bool:
            raise ValueError('release_cuda must be boolean')
        with self._lifecycle.write(),self.lock:
            if release_cuda and self.device.type == 'cuda':
                self.torch.cuda.synchronize(self.device)
            released = dict(gpu_bytes=self.cached_bytes, cpu_bytes=self.cpu_cached_bytes)
            self.cache.clear()
            self.cpu_cache.clear()
            self.cached_bytes = self.cpu_cached_bytes = 0
            self.stats.update(cached_bytes=0, cache_entries=0,
                cpu_cached_bytes=0, cpu_cache_entries=0)
            if release_cuda and self.device.type == 'cuda':
                with self.torch.cuda.device(self.device):
                    self.torch.cuda.empty_cache()
            return released

    def _count(self, shard, rows):
        if 'count' in shard and (type(shard['count']) is not int or shard['count'] != rows):
            raise FrozenCodeChanged('Reference shard count differs from its sealed metadata')

    def _validated(self, shard, refs, dimensions):
        if refs.ndim != 2 or refs.shape[1] != dimensions:
            raise ValueError('Invalid reference dimensions')
        self._count(shard, len(refs))

    def _drop_cpu(self, key):
        previous = self.cpu_cache.pop(key, None)
        if previous is not None:
            self.cpu_cached_bytes -= previous.nbytes

    def _store_cpu(self, key, refs, authorized, *, evict_lru=False):
        if not len(refs) or refs.nbytes > self.cpu_cache_budget:
            return False
        if key in self.cpu_cache:
            return True
        if self.residency == 'subclass_pinned' and not evict_lru:
            needed = self.cpu_cached_bytes + refs.nbytes - self.cpu_cache_budget
            if needed > 0:
                stale = []
                for old_key, old_refs in self.cpu_cache.items():
                    if old_key not in authorized:
                        stale.append(old_key)
                        needed -= old_refs.nbytes
                        if needed <= 0:
                            break
                if needed > 0:
                    return False
                for old_key in stale:
                    self._drop_cpu(old_key)
                    self.stats['cpu_cache_evictions'] += 1
        while self.cpu_cache and self.cpu_cached_bytes + refs.nbytes > self.cpu_cache_budget:
            _, evicted = self.cpu_cache.popitem(last=False)
            self.cpu_cached_bytes -= evicted.nbytes
            del evicted
            self.stats['cpu_cache_evictions'] += 1
        self.cpu_cache[key] = refs
        self.cpu_cached_bytes += refs.nbytes
        self.peak_cpu_cached_bytes = max(self.peak_cpu_cached_bytes, self.cpu_cached_bytes)
        return True

    def _can_store_gpu(self, refs):
        if not len(refs) or refs.nbytes > self.cache_budget:
            return False
        if self.residency == 'subclass_pinned' and self.cached_bytes + refs.nbytes > self.cache_budget:
            return False
        return not self.gpu_reserve_bytes or self._gpu_free() >= self.gpu_reserve_bytes + refs.nbytes

    def _gpu_free(self):
        return self.torch.cuda.mem_get_info(self.device)[0]

    def _store_gpu(self, key, refs, authorized):
        entries, _ = self._offload_gpu(self.cached_bytes + refs.nbytes - self.cache_budget, authorized)
        self.stats['cache_evictions'] += entries
        tensor = self.torch.from_numpy(refs).to(self.device)
        if self.device.type == 'cuda':
            self.stats['reference_transfers'] += 1
            self.stats['reference_uploaded_bytes'] += refs.nbytes
        self._drop_cpu(key)
        self.cache[key] = tensor
        self.cached_bytes += refs.nbytes
        self.peak_cached_bytes = max(self.peak_cached_bytes, self.cached_bytes)
        return tensor

    def _offload_gpu(self, bytes_needed, authorized, *, evict_lru=False):
        entries = released = 0
        while self.cache and released < bytes_needed:
            old_key, evicted = self.cache.popitem(last=False)
            size = evicted.numel() * evicted.element_size()
            self.cached_bytes -= size
            if size <= self.cpu_cache_budget:
                self._store_cpu(old_key, evicted.detach().cpu().numpy(), authorized, evict_lru=evict_lru)
            del evicted
            released += size
            entries += 1
        return entries, released

    def _load(self, shard, dimensions, authorized, *, retain_on_device):
        path = Path(shard['path'])
        if not self.managed:
            try:
                verify_file(path,shard['sha256'],cache=IMMUTABLE_FILES)
            except FrozenCodeChanged as exc:
                raise FrozenCodeChanged('Reference shard checksum mismatch') from exc
            finally:
                self.stats['file_verification_process']=dict(process_scope=True,**IMMUTABLE_FILES.stats)
            self.stats['sha_checks'] += 1
        key = self._shard_key(shard)
        if key in self.cache:
            tensor = self.cache.pop(key)
            self.cache[key] = tensor
            self._validated(shard, tensor, dimensions)
            self.stats['cache_hits'] += 1
            return tensor, True
        if key in self.cpu_cache:
            refs = self.cpu_cache.pop(key)
            self.cpu_cache[key] = refs
            self._validated(shard, refs, dimensions)
            self.stats['cpu_cache_hits'] += 1
        else:
            self.stats['cpu_cache_misses'] += 1
            started = time.monotonic()
            refs = self._decode_shard(path, key)
            self.stats['reference_read_decode_seconds'] += time.monotonic() - started
            if refs.dtype != np.dtype('float32'):
                raise ValueError('Reference features must use sealed FP32 storage')
            self._validated(shard, refs, dimensions)
            if not np.isfinite(refs).all():
                raise ValueError('Invalid reference dimensions or nonfinite features')
            refs = np.ascontiguousarray(refs)
            self.stats['decoded_shards'] += 1
            self.stats['decoded_bytes'] += refs.nbytes
            self.stats['temporary_decoded_bytes_peak'] = max(
                self.stats['temporary_decoded_bytes_peak'], refs.nbytes)
        self.stats['cache_misses'] += 1
        if retain_on_device and self._can_store_gpu(refs):
            return self._store_gpu(key, refs, authorized), True
        if key not in self.cpu_cache and not self._store_cpu(key, refs, authorized):
            self.stats['uncached_shard_loads'] += 1
        return refs, False

    @staticmethod
    def _mirror_signature(path):
        data = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(data.st_mode):
            return None
        return data.st_dev, data.st_ino, data.st_size, data.st_mtime_ns, data.st_ctime_ns

    def _shard_key(self, shard):
        return (shard.get('id') or shard['path']) if self.managed else shard['sha256']

    def _decode_shard(self, source, checksum):
        if self.managed:
            mirror = self.reference_mirror / (Path(checksum).name + '.npz') if self.reference_mirror else None
            if mirror is not None and mirror.is_file():
                try:
                    with np.load(mirror, allow_pickle=False) as archive:
                        features = archive['features']
                    self.stats['reference_mirror_hits'] += 1
                    return features
                except (OSError, BadZipFile, ValueError, KeyError):
                    pass
            with np.load(source, allow_pickle=False) as archive:
                return archive['features']
        if self.reference_mirror is not None:
            mirror = self.reference_mirror / (checksum + '.npz')
            try:
                signature = self._mirror_signature(mirror)
                if signature is not None:
                    if self._verified_mirrors.get(checksum) != signature and sha(mirror) == checksum:
                        self._verified_mirrors[checksum] = signature
                    if self._verified_mirrors.get(checksum) == signature:
                        with np.load(mirror, allow_pickle=False) as archive:
                            features = archive['features']
                        if self._mirror_signature(mirror) == signature:
                            self.stats['reference_mirror_hits'] += 1
                            return features
            except (OSError, BadZipFile, ValueError, KeyError):
                self._verified_mirrors.pop(checksum, None)
        with np.load(source, allow_pickle=False) as archive:
            return archive['features']

    def nearest(self, query, shards, block=2048, *, on_progress=None):
        if self.gpu_reserve_bytes and self.device.type == 'cuda':
            with self._lifecycle.write():
                if on_progress is not None:
                    on_progress()
                return self._nearest_adaptive(query, tuple(shards), block, on_progress)
        with self._lifecycle.read():
            if on_progress is not None:
                on_progress()
            if self.device.type=='cuda':
                with self.torch.cuda.stream(self.torch.cuda.Stream(device=self.device)):
                    return self._nearest(query, shards, block, on_progress=on_progress)
            return self._nearest(query, shards, block, on_progress=on_progress)

    def _nearest_adaptive(self, query, shards, block, on_progress=None):
        cuda = self.torch.cuda
        authorized = {self._shard_key(shard) for shard in shards}
        offloaded = Counter()
        free = self._gpu_free()
        if free < self.gpu_reserve_bytes:
            cuda.empty_cache()
            free = self._gpu_free()
        while free < self.gpu_reserve_bytes and self.cache:
            offloaded.update(self._release_gpu_pressure(self.gpu_reserve_bytes - free, authorized))
            free = self._gpu_free()

        result = None
        reason = 'low_vram'
        if free >= self.gpu_reserve_bytes:
            result = self._try_cuda_search(query, shards, block, cache_on_device=not offloaded,
                                           on_progress=on_progress)
            if result is None:
                reason = 'cuda_oom'
                offloaded.update(self._release_gpu_pressure(self.cached_bytes, authorized))
                if self._gpu_free() >= self.gpu_reserve_bytes:
                    result = self._try_cuda_search(query, shards, block, cache_on_device=False,
                                                   on_progress=on_progress)

        fallback = result is None
        if fallback:
            result = self._nearest(query, shards, block, device=self.torch.device('cpu'),
                                   on_progress=on_progress)
            self.stats['memory_fallback'] = reason
        if fallback or offloaded['cache_evictions']:
            self.stats.update(gpu_offloaded_entries=offloaded['cache_evictions'],
                              gpu_offloaded_bytes=offloaded['gpu_offloaded_bytes'])
            self.stats['cache_evictions'] += offloaded['cache_evictions']
            self.stats['cpu_cache_evictions'] += offloaded['cpu_cache_evictions']
        return result

    def _try_cuda_search(self, query, shards, block, *, cache_on_device, on_progress=None):
        cuda = self.torch.cuda
        try:
            with cuda.stream(cuda.Stream(device=self.device)):
                return self._nearest(query, shards, block, cache_on_device=cache_on_device,
                                     on_progress=on_progress)
        except cuda.OutOfMemoryError:
            return None

    def _release_gpu_pressure(self, bytes_needed, authorized):
        cuda = self.torch.cuda
        self.stats = dict(cpu_cache_evictions=0)
        with self.lock:
            if bytes_needed and self.cache:
                cuda.synchronize(self.device)
            entries, released = self._offload_gpu(bytes_needed, authorized, evict_lru=True)
        cuda.empty_cache()
        return dict(cache_evictions=entries, gpu_offloaded_bytes=released,
                    cpu_cache_evictions=self.stats['cpu_cache_evictions'])

    def _nearest(self, query, shards, block=2048, *, device=None, cache_on_device=True, on_progress=None):
        if type(block) is not int or block < 1:
            raise ValueError('Reference block must be a positive integer')
        query = np.asarray(query, dtype='float32')
        if query.ndim != 2 or not len(query) or not query.shape[1] or not np.isfinite(query).all():
            raise ValueError('Query must be a nonempty finite FP32 matrix')
        query = np.ascontiguousarray(query)
        shards = tuple(shards)
        authorized = {self._shard_key(shard) for shard in shards}
        torch = self.torch
        device = self.device if device is None else device
        retain_on_device = cache_on_device and device == self.device
        self.stats = dict(device=str(device), cuda=device.type == 'cuda',
            sha_checks=0, cache_hits=0, cache_misses=0, cache_evictions=0,
            cpu_cache_hits=0, cpu_cache_misses=0, cpu_cache_evictions=0,
            uncached_shard_loads=0, temporary_decoded_bytes_peak=0,
            decoded_shards=0, decoded_bytes=0, reference_transfers=0, reference_uploaded_bytes=0,
            reference_read_decode_seconds=0., reference_mirror_hits=0,
            query_transfers=0, query_workspace_bytes=0, reference_features=0, query_features=len(query),
            largest_product_elements=0, streamed_reference_blocks=0)
        context = torch.autocast(device_type=device.type, enabled=False)
        with torch.inference_mode(), context:
            if device.type == 'cuda':
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.set_float32_matmul_precision('highest')
            result = np.full(len(query), np.inf, dtype='float32')
            workspace_bytes = query.nbytes + result.nbytes
            retain_query = device.type == 'cpu' or (
                workspace_bytes <= QUERY_RESIDENCY_BYTES
                and self._gpu_free() >= self.gpu_reserve_bytes + workspace_bytes)
            if retain_query:
                queries = torch.from_numpy(query).to(device)
                minima = torch.from_numpy(result).to(device)
                self.stats['query_transfers'] += int(device.type == 'cuda')
                self.stats['query_workspace_bytes'] = workspace_bytes
            else:
                self.stats['query_workspace_bytes'] = min(self.query_block, len(query))*query.shape[1]*query.itemsize
            for shard in shards:
                with self.lock:
                    refs, resident = self._load(shard, query.shape[1], authorized, retain_on_device=retain_on_device)
                if resident and device.type == 'cuda':
                    refs.record_stream(torch.cuda.current_stream(device))
                self.stats['reference_features'] += len(refs)
                for start in range(0, len(refs), block):
                    reference = refs[start:start+block]
                    if not resident:
                        reference = torch.from_numpy(reference).to(device)
                        self.stats['streamed_reference_blocks'] += 1
                        if device.type == 'cuda':
                            self.stats['reference_transfers'] += 1
                            self.stats['reference_uploaded_bytes'] += reference.numel()*reference.element_size()
                    for begin in range(0, len(query), self.query_block):
                        end = min(begin+self.query_block, len(query))
                        if retain_query:
                            tensor = queries[begin:end]
                        else:
                            tensor = torch.from_numpy(query[begin:end]).to(device)
                            self.stats['query_transfers'] += 1
                        product = tensor @ reference.T
                        self.stats['largest_product_elements'] = max(
                            self.stats['largest_product_elements'], product.numel())
                        values = torch.clamp(1-product.max(dim=1).values, min=0)
                        if retain_query:
                            distance = minima[begin:end]
                            torch.minimum(distance, values, out=distance)
                        else:
                            distance = result[begin:end]
                            np.minimum(distance, values.cpu().numpy(), out=distance)
                        del product, values, tensor, distance
                    del reference
                del refs
                if on_progress is not None:
                    on_progress()
            if not self.stats['reference_features']:
                raise ValueError('AnomalyDINO unavailable: no independent references in this category')
            if retain_query and device.type == 'cuda':
                result = minima.cpu().numpy()
        self.stats.update(cached_bytes=self.cached_bytes, cache_budget_bytes=self.cache_budget,
            cache_entries=len(self.cache), peak_cached_bytes=self.peak_cached_bytes,
            cpu_cached_bytes=self.cpu_cached_bytes, cpu_cache_budget_bytes=self.cpu_cache_budget,
            cpu_cache_entries=len(self.cpu_cache), peak_cpu_cached_bytes=self.peak_cpu_cached_bytes,
            residency=self.residency,
            max_product_elements=self.query_block*block)
        return result
