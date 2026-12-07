from copy import copy
from dataclasses import dataclass
import fcntl
from pathlib import Path

from harnessad.core.common import ROOT,read_json
from harnessad.execution.bounded_transport import HttpGate, PipelineState
from harnessad.execution.pipeline_transport import PipelinedFlashClient

DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/'configs/network.json'
CAMPAIGN_ROOT=ROOT/'artifacts/harness'

@dataclass(frozen=True)
class NetworkConfig:
    max_inflight: int | None = 14
    max_queued: int = 8
    task_window: int | None = None
    mode: str = 'fixed'

    def __post_init__(self):
        if self.mode not in ('fixed','until_429') or type(self.max_queued) is not int or self.max_queued < 1:
            raise ValueError('Invalid HTTP dispatch mode or queue capacity')
        if self.mode == 'until_429':
            if self.max_inflight is not None or type(self.task_window) is not int or self.task_window < 1:
                raise ValueError('until_429 requires no fixed HTTP limit and an explicit positive task window')
            return
        if type(self.max_inflight) is not int or self.max_inflight < 1:
            raise ValueError('Fixed HTTP concurrency must be a positive integer')
        window = self.max_inflight+self.max_queued if self.task_window is None else self.task_window
        if type(window) is not int or not 1 <= window <= self.max_inflight+self.max_queued:
            raise ValueError('Task window must fit within network inflight plus ready queue capacity')
        object.__setattr__(self, 'task_window', window)

    @property
    def scheduler_workers(self):
        return min(32, self.task_window) if self.mode == 'until_429' else self.max_inflight

    @classmethod
    def from_dict(cls, value=None):
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value)-{'max_inflight', 'max_queued', 'task_window', 'mode'}:
            raise ValueError('Unknown network configuration fields')
        return cls(**value)

    def as_dict(self):
        value = dict(max_inflight=self.max_inflight, max_queued=self.max_queued, task_window=self.task_window)
        if self.mode != 'fixed': value['mode'] = self.mode
        return value

    def plan_limits(self):
        return dict(api_inflight=self.max_inflight, api_queue=self.max_queued, episode_window=self.task_window)

def load_network(path=None):
    return NetworkConfig.from_dict(read_json(path or DEFAULT_CONFIG))

class NetworkLayer:
    def __init__(self, folder, config=None, identity=None):
        self.folder=Path(folder).resolve();self._campaign_lock=None
        self.require_campaign_lock=False
        self.config = config if isinstance(config, NetworkConfig) else NetworkConfig.from_dict(config)
        cfg = self.config
        self.state = PipelineState(folder, cfg.max_inflight, cfg.task_window, identity, cfg.max_queued)
        if cfg.mode == 'until_429':
            from harnessad.execution.rate_limit import Until429Gate
            self.gate = Until429Gate(self.state)
        else:
            self.gate = HttpGate(self.state)
        self.client_type = type('NetworkFlashClient', (PipelinedFlashClient,), {'gate':self.gate})
        self._bindings = []

    def enable_durable_requests(self, control=None, *, buffer_tasks=False, key_pool=None, request_root=None):
        from harnessad.transport.durable import DurableRequests
        self.state.buffer_tasks=buffer_tasks
        if getattr(self,'durable_requests',None) is not None:
            if control is not None:
                self.durable_requests.set_control(control)
                self.gate.admission_check=control.check
            return self
        durable=DurableRequests(request_root or self.folder/'durable_requests',self.state.identity,control,
            key_pool=key_pool)
        layer=self
        previous=self.client_type
        def preflight(messages,tools):
            from harnessad.core.policy import validate_tool_contracts
            from harnessad.core.prompt_language import messages_english
            validate_tool_contracts(tools)
            messages_english(messages)
        class DurableNetworkFlashClient(previous):
            durable_requests=True
            fail_on_unknown_outcome=True

            def managed_prepared_request(client, request_id):
                return durable.managed_prepared_request(request_id)

            def complete(client,messages,tools,request_id,*,tool_choice=None):
                preflight(messages,tools)
                return super().complete(messages,tools,request_id,tool_choice=tool_choice)
            def _complete_transport(client,messages,tools,request_id,*,tool_choice=None):
                preflight(messages,tools)

                def send(key_env=None):
                    if key_env is None:
                        return super(DurableNetworkFlashClient,client)._complete_transport(
                            messages,tools,request_id,tool_choice=tool_choice)
                    from harnessad.transport.api_archive import api_scope

                    selected=copy(client)
                    selected.config=dict(client.config,key_env=key_env)
                    with api_scope(credential_slot=key_env):
                        return super(DurableNetworkFlashClient,selected)._complete_transport(
                            messages,tools,request_id,tool_choice=tool_choice)

                return durable.complete(client,messages,tools,request_id,send,tool_choice=tool_choice)
        self.client_type=DurableNetworkFlashClient
        self.durable_requests=durable
        if control is not None:self.gate.admission_check=control.check
        for module,_ in self._bindings:
            if module.FlashClient is previous:module.FlashClient=self.client_type
        return self

    def enable_unknown_retries(self,authorization):
        from harnessad.transport.unknown_retry import UnknownRetryPolicy
        from harnessad.core.common import FrozenCodeChanged
        durable=getattr(self,'durable_requests',None)
        if durable is None:
            raise FrozenCodeChanged('Streaming retry authorization requires durable requests first')
        if getattr(durable,'unknown_retry',None) is not None:
            if durable.unknown_retry.authorization!=authorization:
                raise FrozenCodeChanged('Streaming retry authorization changed')
            return self
        durable.unknown_retry=UnknownRetryPolicy(self.folder/'unknown_retries',self.state.identity,authorization)
        return self

    def client(self, config):
        return self.client_type(config)

    def start(self):
        cwd = Path.cwd().resolve()
        campaign_roots = (CAMPAIGN_ROOT.resolve(), (cwd / 'artifacts/harness').resolve(),
                          (cwd / 'artifacts/harnessad').resolve())
        if (self.require_campaign_lock or any(
                self.folder.is_relative_to(root) for root in campaign_roots)) and self._campaign_lock is None:
            CAMPAIGN_ROOT.mkdir(parents=True,exist_ok=True)
            lock_path=CAMPAIGN_ROOT/'.api_campaign.lock'
            lock=lock_path.open('r' if lock_path.exists() else 'a')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();raise RuntimeError('Another Harness campaign owns the global API gate')
            self._campaign_lock=lock
        try:
            if not self.state.buffer_tasks:
                self.state.start_writer()
        except BaseException:
            self._release_campaign();raise
        return self

    def _release_campaign(self):
        if self._campaign_lock is not None:
            self._campaign_lock.close();self._campaign_lock=None

    def install_legacy_clients(self):
        if self._bindings:
            return
        import harnessad.transport.api
        import harnessad.inspection.runtime
        for module in (harnessad.transport.api, harnessad.inspection.runtime):
            self._bindings.append((module, module.FlashClient))
            module.FlashClient = self.client_type

    def close(self):
        try:self.state.close()
        finally:self._release_campaign()
        for module, previous in reversed(self._bindings):
            if module.FlashClient is self.client_type:
                module.FlashClient = previous
        self._bindings.clear()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
