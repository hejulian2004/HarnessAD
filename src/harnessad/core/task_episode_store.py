from pathlib import Path

from harnessad.core.json_store import EMPTY_CHAIN, JsonStore, StoreError
from harnessad.core.managed_runtime import managed

class TaskEpisodeStore(JsonStore):
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.directory = self.path.with_suffix('.records')
        self.readonly = False
        self.pending = []
        self.in_transaction = False
        self.version = 0
        self.chain = None if managed() else EMPTY_CHAIN
        self.tables = {}
        if self.path.is_file():
            source = JsonStore(self.path, readonly=True)
            try:
                self.version = source.version
                self.chain = source.chain
                self.tables = source.tables
            finally:
                source.close()
        self.buffered = {}

    def _refresh(self):
        pass

    def begin(self):
        if self.in_transaction:
            raise StoreError('Nested transaction')
        self.in_transaction = True

    def commit(self):
        if not self.in_transaction:
            return
        for table, key, row in self.pending:
            records = self.tables.setdefault(table, {})
            if row is None:
                records.pop(key, None)
            else:
                records[key] = row
            self.buffered[(table, key)] = row
        self.rollback()

    def rollback(self):
        self.pending = []
        self.in_transaction = False

    def flush(self):
        if self.in_transaction:
            raise StoreError('Cannot publish an open episode transaction')
        if not self.buffered and self.path.is_file():
            return
        target = JsonStore(self.path)
        try:
            with target:
                if target.version != self.version or target.chain != self.chain:
                    raise StoreError('Another writer changed the episode')
                target.pending.extend((table, key, row) for (table, key), row in self.buffered.items())
            self.version = target.version
            self.chain = target.chain
        finally:
            target.close()
        self.buffered.clear()
