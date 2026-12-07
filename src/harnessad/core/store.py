import base64
import io
from harnessad.core.json_store import JsonStore
from pathlib import Path
import numpy as np
from PIL import Image
from harnessad.core.common import digest, encoded, immutable_json, read_json, write_json
from harnessad.core.managed_runtime import managed

class Episode:
    def __init__(self, folder, identity, readonly=False, *, run_root=None, buffer_task=False):
        self.folder = Path(folder).resolve()
        self._message_images = None
        if readonly:
            from harnessad.core.artifact_paths import read_resource_layout
            read_resource_layout(self.folder)
            self.db = JsonStore(self.folder / 'episode.json', readonly=True)
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        immutable_json(self.folder / 'identity.json', identity)
        from harnessad.core.artifact_paths import ensure_resource_layout
        ensure_resource_layout(self.folder,identity,run_root=run_root)
        if buffer_task:
            from harnessad.core.task_episode_store import TaskEpisodeStore
            self.db = TaskEpisodeStore(self.folder / 'episode.json')
            self._message_images = {}
        else:
            self.db = JsonStore(self.folder / 'episode.json')

    @property
    def buffers_task(self):
        return self._message_images is not None

    def persist_task_state(self):
        if self.buffers_task:
            self.db.flush()
            state = self.state()
            if state is not None:
                self._write_status(state)

    def close(self):
        self.db.close()

    def event(self, kind, value):
        with self.db:
            return self.db.insert('events', (kind, encoded(value)), ('kind', 'value')).lastrowid

    def checkpoint(self, value, *, event=None):
        with self.db:
            if event is not None:
                kind, payload = event
                self.db.insert('events', (kind, encoded(payload)), ('kind', 'value'))
            self.db.insert('state', (1, encoded(value)), replace=True)
        if not self.buffers_task:
            self._write_status(value)

    def _write_status(self, value):
        write_json(self.folder / 'status.json', {k: value[k] for k in
                   ('status', 'turn', 'tool_calls') if k in value})

    def state(self):
        import json
        row = self.db.select('state', ('value',), where=lambda row: row['id'] == 1).fetchone()
        return json.loads(row[0]) if row else None

    def cached_call(self, call_id, action):
        import json
        row = self.db.select('calls', ('action', 'result'), where=lambda row: row['id'] == call_id).fetchone()
        if row and row[0] != encoded(action):
            raise ValueError('Tool call ID reused with different arguments')
        return json.loads(row[1]) if row else None

    def save_call(self, call_id, action, result, *, observation=None):
        with self.db:
            self.db.insert('calls', (call_id, encoded(action), encoded(result)))
            if observation is not None:
                self.db.insert('events', ('tool_result', encoded(observation)), ('kind', 'value'))

    def register(self, kind, array, metadata,*,placement=None):
        pixels = np.asarray(array)
        buffer = io.BytesIO()
        if kind == 'image':
            Image.fromarray(pixels.astype('uint8')).save(buffer, format='PNG')
            suffix = '.png'
        else:
            np.save(buffer, pixels, allow_pickle=False)
            suffix = '.npy'
        import hashlib
        checksum = None if managed() else hashlib.sha256(buffer.getvalue()).hexdigest()
        record = dict(metadata, kind=kind, shape=list(pixels.shape), sha256=checksum)
        if managed():
            record['id'] = f"{kind}_{len(self.db.select('resources', ('id',))) + 1:06d}"
        else:
            record['id'] = kind + '_' + digest(record)[:24]
        from harnessad.core.artifact_paths import materialize_resource,resource_target
        import json
        existing=self.db.select('resources', ('value',), where=lambda row: row['id'] == record['id']).fetchone()
        if existing is not None:return materialize_resource(self.folder,json.loads(existing[0]))
        path,relative=resource_target(self.folder,kind,metadata,checksum or record['id'],suffix,placement=placement)
        path.parent.mkdir(parents=True,exist_ok=True)
        if managed() or not path.exists():
            path.write_bytes(buffer.getvalue())
        record['path'] = relative
        with self.db:
            self.db.insert('resources', (record['id'], encoded(record)), ignore=True)
        return materialize_resource(self.folder,record)

    def get(self, key, kind=None):
        import json
        row = self.db.select('resources', ('value',), where=lambda row: row['id'] == key).fetchone()
        if not row:
            key=self.resolve_resource_id(key)
            row=self.db.select('resources', ('value',), where=lambda row: row['id'] == key).fetchone()
        if not row:
            raise ValueError('Unknown evidence ID')
        record = json.loads(row[0])
        if kind and record['kind'] != kind:
            raise ValueError('Evidence type mismatch')
        from harnessad.core.artifact_paths import materialize_resource
        return materialize_resource(self.folder,record)

    def resolve_resource_id(self,key):
        from harnessad.inspection.resource_aliases import ResourceAliases
        return ResourceAliases(self).resolve(key)

    def array(self, key, kind=None):
        item = self.get(key, kind)
        if item['kind'] == 'image':
            with Image.open(item['path']) as image:
                return np.array(image.convert('RGB'))
        return np.load(item['path'], allow_pickle=False)

    def image(self, rgb, parent=None, transform=None, display='rgb',*,placement=None):
        matrix = np.eye(3) if parent is None else np.array(parent['to_root']) @ np.array(transform)
        return self.register('image', rgb, dict(root_id=self.root_id(parent) if parent else None,
                    to_root=matrix.tolist(), display=display,
                    parent_id=parent['id'] if parent else None),placement=placement)

    def ingest(self, path):
        with Image.open(path) as image:
            rgb = np.array(image.convert('RGB'))
        item = self.image(rgb)
        return item

    def root_id(self, item):
        return item['root_id'] or item['id']

    def image_message(self, ids, text='Tool observations; images are not labels.'):
        parts = [dict(type='text', text=text)]
        for key in ids:
            item = self.get(key, 'image')
            if self._message_images is None:
                payload = base64.b64encode(Path(item['path']).read_bytes()).decode()
            else:
                image_id = item['id']
                if image_id not in self._message_images:
                    self._message_images[image_id] = base64.b64encode(Path(item['path']).read_bytes()).decode()
                payload = self._message_images[image_id]
            parts.extend([dict(type='text', text=encoded({k: item[k] for k in
                          ('id', 'shape', 'to_root', 'display')})),
                          dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
                               payload))])
        return dict(role='user', content=parts)

    def storage_value(self,value):
        if isinstance(value,dict):
            result={key:self.storage_value(item) for key,item in value.items()}
            if {'id','kind','sha256','path'}<=set(value):
                import json
                row=self.db.select('resources', ('value',), where=lambda row: row['id'] == value['id']).fetchone()
                if row is not None:
                    raw=json.loads(row[0])
                    from harnessad.core.artifact_paths import resource_file
                    if (value['kind'] != raw['kind'] or value['path'] not in (raw['path'], str(resource_file(self.folder, raw)))):
                        raise ValueError('Tool result changed its registered resource address or identity')
                    result['path']=raw['path']
            return result
        if isinstance(value,(list,tuple)):return [self.storage_value(item) for item in value]
        return value

    def export(self, *, summarize=False, recovery_origin=None):
        import hashlib
        import json
        import os
        import tempfile
        from harnessad.inspection.resource_aliases import ResourceAliases

        collector = None
        if recovery_origin is not None and not summarize:
            raise ValueError('Recovered execution evidence requires a Detection summary')
        self.persist_task_state()
        if summarize and not managed():
            from harnessad.inspection.trace_summary import TraceObservations
            collector = TraceObservations(read_json(self.folder / 'identity.json'))
        events_sha = hashlib.sha256() if collector is not None else None
        path = self.folder / 'events.jsonl'
        fd, temporary = tempfile.mkstemp(dir=self.folder, prefix='.events-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                for seq, kind, raw in self.db.select('events', ('seq', 'kind', 'value'), order=('seq',)):
                    event = dict(seq=seq, kind=kind, value=json.loads(raw))
                    payload = encoded(event).encode()
                    stream.write(payload + b'\n')
                    if collector is not None:
                        events_sha.update(payload + b'\n')
                        collector.observe(event, payload)
                if collector is not None:
                    stream.flush()
                    os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        aliases = ResourceAliases(self)
        if aliases.entries:
            write_json(self.folder / 'resource_aliases.json', aliases.snapshot())
        resources = [json.loads(row[0]) for row in self.db.select('resources', ('value',), order=('id',))]
        write_json(self.folder / 'resources.json', resources)
        if collector is not None:
            state = self.state() or {}
            collector.export(self.folder, resources, events_sha.hexdigest(),
                             roots=state.get('roots'), recovery_origin=recovery_origin)
