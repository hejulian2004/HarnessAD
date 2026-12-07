from contextlib import contextmanager
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import threading

from harnessad.core.common import FrozenCodeChanged, digest, read_json, write_json
from harnessad.core.managed_runtime import managed

class StoreError(ValueError):
    pass

class DuplicateRecord(StoreError):
    pass

SCHEMAS = {
    'resources': (('id', 'value'), 'id', ()),
    'events': (('seq', 'kind', 'value'), 'seq', ()),
    'state': (('id', 'value'), 'id', ()),
    'calls': (('id', 'action', 'result'), 'id', ()),
    'resource_aliases': (('seq', 'alias', 'resource_id', 'value'), 'seq', ('alias', 'resource_id')),
    'usage': (('id', 'cost', 'value'), 'id', ()),
    'meta': (('key', 'value'), 'key', ()),
    'categories': (('id', 'name', 'canonical', 'description', 'revision'), 'id', ('canonical',)),
    'commits': (('revision', 'task', 'binding', 'value'), 'revision', ('task',)),
    'contributions': (('id', 'category', 'revision', 'value'), 'id', ()),
    'governance_events': (('revision', 'action_id', 'value'), 'revision', ('action_id',)),
    'graph_checkpoints': (('id', 'value'), 'id', ()),
    'graph_writes': (('id', 'value'), 'id', ()),
}
PROTOCOL = 'json_records_v2'
MANAGED_PROTOCOL = 'experiment_json_records_v1'
EMPTY_CHAIN = digest(PROTOCOL)
_LOCKS = {}
_LOCK = threading.Lock()

class Rows(list):
    def fetchone(self):
        return self[0] if self else None

    def fetchall(self):
        return list(self)

class Change:
    def __init__(self, key=None, count=0):
        self.lastrowid = key
        self.rowcount = count

class JsonStore:
    def __init__(self, path, *, readonly=False, verify=None):
        self.path = Path(path).resolve()
        if self.path.suffix != '.json':
            raise StoreError('JSON storage requires an explicit .json path')
        self.readonly = readonly
        self.verify = not managed() if verify is None else verify
        self.directory = self.path.with_suffix('.records')
        self.tables = {}
        self.version = 0
        self.chain = EMPTY_CHAIN if self.verify else None
        self.pending = []
        self.in_transaction = False
        with _LOCK:
            self._lock = _LOCKS.setdefault(str(self.path), threading.RLock())
        if not self.path.exists():
            if readonly:
                raise FileNotFoundError(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.directory.mkdir(exist_ok=True)
            with self._locked():
                if not self.path.exists():
                    write_json(self.path, self._head(0, self.chain))
        self._refresh()

    def _head(self, version, chain):
        if self.verify:
            return dict(protocol=PROTOCOL, version=version, chain=chain)
        return dict(protocol=MANAGED_PROTOCOL, version=version)

    @contextmanager
    def _locked(self):
        with self._lock:
            with self.path.with_suffix('.lock').open('a+b') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream, fcntl.LOCK_UN)

    def _refresh(self):
        head = read_json(self.path)
        protocol = PROTOCOL if self.verify else MANAGED_PROTOCOL
        if (not isinstance(head, dict) or head.get('protocol') != protocol
                or type(head.get('version')) is not int
                or self.verify and not isinstance(head.get('chain'), str)):
            raise StoreError('Invalid JSON record manifest')
        if head['version'] < self.version:
            raise StoreError('JSON store revision moved backwards')
        tables = dict(self.tables)
        changed = set()
        chain = self.chain
        for number in range(self.version + 1, head['version'] + 1):
            value = read_json(self.directory / f'{number:012d}.json')
            if (not isinstance(value, dict) or set(value) != {'version', 'changes'}
                    or type(value.get('version')) is not int or value['version'] != number
                    or not isinstance(value.get('changes'), list)):
                raise StoreError('JSON transaction sequence changed')
            if self.verify:
                chain = digest([chain, value])
            for table, key, row in value['changes']:
                if table not in changed:
                    tables[table] = dict(tables.get(table, {}))
                    changed.add(table)
                records = tables[table]
                if row is None:
                    records.pop(key, None)
                else:
                    records[key] = row
        if self.verify and chain != head['chain']:
            raise FrozenCodeChanged('Committed JSON record contents changed')
        self.tables = tables
        self.version = head['version']
        self.chain = chain

    def begin(self):
        if self.in_transaction:
            raise StoreError('Nested transaction')
        if self.readonly:
            self._refresh()
            self.in_transaction = True
            return
        self._guard = self._locked()
        self._guard.__enter__()
        try:
            self._refresh()
            self.pending = []
            self.in_transaction = True
        except BaseException:
            self._guard.__exit__(None, None, None)
            raise

    def _view(self, table):
        if table not in SCHEMAS:
            raise StoreError('Unknown record collection: ' + table)
        if not self.in_transaction:
            self._refresh()
        result = dict(self.tables.get(table, {}))
        for name, key, row in self.pending:
            if name == table:
                if row is None:
                    result.pop(key, None)
                else:
                    result[key] = row
        return result

    def select(self, table, columns=None, *, where=None, order=(), reverse=False, limit=None):
        records = list(self._view(table).values())
        if where:
            records = [row for row in records if where(row)]
        if order:
            records.sort(key=lambda row: tuple(row[k] for k in order), reverse=reverse)
        if limit is not None:
            records = records[:limit]
        if columns is None:
            return deepcopy(records)
        return Rows(tuple(row[col] if isinstance(col, str) else col(row) for col in columns) for row in records)

    def maximum(self, table, column):
        return max((row[column] for row in self._view(table).values()), default=0)

    def usage_totals(self):
        rows = self._view('usage').values()
        return Rows([(sum(row['cost'] or 0 for row in rows), sum(row['cost'] is None for row in rows))])

    def files(self):
        if not self.in_transaction:
            self._refresh()
        return [self.path] + [self.directory / f'{n:012d}.json' for n in range(1, self.version + 1)]

    def _change(self, table, key, value):
        if self.readonly:
            raise StoreError('Read-only JSON store')
        if not self.in_transaction:
            with self:
                self.pending.append([table, key, deepcopy(value)])
        else:
            self.pending.append([table, key, deepcopy(value)])

    def insert(self, table, values, columns=None, *, ignore=False, replace=False):
        if not self.in_transaction:
            with self:
                return self.insert(table, values, columns, ignore=ignore, replace=replace)
        fields, primary, unique = SCHEMAS[table]
        row = dict(zip(columns or fields, values, strict=True))
        if primary not in row:
            row[primary] = self.maximum(table, primary) + 1
        if set(row) != set(fields):
            raise StoreError('Incomplete JSON record for ' + table)
        key = row[primary]
        records = self._view(table)
        collisions = [old for old in records.values() if old[primary] == key or any(old[col] == row[col] for col in unique)]
        if collisions:
            if ignore:
                return Change(count=0)
            if not replace:
                raise DuplicateRecord('Duplicate record in ' + table)
            for old in collisions:
                self._change(table, old[primary], None)
        self._change(table, key, row)
        return Change(key, 1)

    def update(self, table, values, *, where):
        if not self.in_transaction:
            with self:
                return self.update(table, values, where=where)
        count = 0
        for key, row in self._view(table).items():
            if where(row):
                self._change(table, key, dict(row, **values))
                count += 1
        return Change(count=count)

    def delete(self, table, *, where):
        if not self.in_transaction:
            with self:
                return self.delete(table, where=where)
        count = 0
        for key, row in self._view(table).items():
            if where(row):
                self._change(table, key, None)
                count += 1
        return Change(count=count)

    def commit(self):
        if not self.in_transaction:
            return
        try:
            if self.pending:
                number = self.version + 1
                record = dict(version=number, changes=self.pending)
                chain = digest([self.chain, record]) if self.verify else None
                write_json(self.directory / f'{number:012d}.json', record)
                records_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(records_fd)
                finally:
                    os.close(records_fd)
                write_json(self.path, self._head(number, chain))
                directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                for table, key, row in self.pending:
                    records = self.tables.setdefault(table, {})
                    if row is None:
                        records.pop(key, None)
                    else:
                        records[key] = row
                self.version = number
                self.chain = chain
        finally:
            self.pending = []
            self.in_transaction = False
            if not self.readonly:
                self._guard.__exit__(None, None, None)

    def rollback(self):
        if self.in_transaction:
            self.pending = []
            self.in_transaction = False
            if not self.readonly:
                self._guard.__exit__(None, None, None)

    def close(self):
        self.rollback()

    def __enter__(self):
        self.begin()
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.commit()
        else:
            self.rollback()
