from copy import deepcopy
import json
import math
from harnessad.core.json_store import JsonStore
from threading import RLock
import time
import urllib.error
import urllib.request
from pathlib import Path
from harnessad.core.common import FrozenCodeChanged, encoded, resolve
from harnessad.core.task_response_buffer import buffering, defer_response_commit
from harnessad.transport.api_archive import RequestArchive, read_record, materialize, read_blob

class APIHTTPFailure(RuntimeError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details

def http_error_details(error, audit, secrets=()):
    value = None
    from harnessad.core.task_response_buffer import payload_exists
    if payload_exists(audit.folder / 'response.json'):
        record = read_record(audit.folder / 'response.json')
        value = materialize(record.get('body'), audit.archive.root)
        if value is None and record.get('raw_blob'):
            value = read_blob(record['raw_blob'], audit.archive.root)[:8192].decode('utf-8', errors='replace')
    if value is None:
        try:
            raw = error.read(8192)
            if raw:
                try:
                    value = json.loads(raw)
                except (ValueError, TypeError):
                    value = raw.decode('utf-8', errors='replace')
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    provider = value.get('error', value) if isinstance(value, dict) else value
    fields = {}
    if isinstance(provider, str):
        provider = dict(message=provider)
    if isinstance(provider, dict):
        for name in ('code', 'type', 'message'):
            item = provider.get(name)
            if isinstance(item, (str, int, float)) and not isinstance(item, bool):
                item = str(item)
                for secret in secrets:
                    if secret:
                        item = item.replace(secret, '[redacted]')
                fields[name] = item[:2000]
    return dict(http_status=error.code, error=fields)

def http_failure(error, audit, secrets=()):
    details = http_error_details(error, audit, secrets)
    fields = details['error']
    text = fields.get('message') or fields.get('code') or fields.get('type') or ''
    return APIHTTPFailure('API HTTP ' + str(error.code) + (': ' + text[:500] if text else ''), details)

class BudgetExceeded(ValueError):
    pass

def reservation_input_price(config):
    price = config['input_cny_per_million']
    cached = config.get('cached_input_cny_per_million')
    return price if cached is None else max(price, cached)

def usage_cost(usage, config):
    prompt = usage.get('prompt_tokens'); output = usage.get('completion_tokens')
    if any(type(value) is not int or value < 0 for value in (prompt, output)):
        return None
    input_price = config.get('input_cny_per_million'); output_price = config.get('output_cny_per_million')
    cached_price = config.get('cached_input_cny_per_million')
    if any(price is not None and (type(price) not in (int, float) or not math.isfinite(price) or price < 0)
            for price in (input_price, output_price, cached_price)):
        return None
    if input_price is None or output_price is None:
        return None
    details = usage.get('prompt_tokens_details')
    cached = details.get('cached_tokens') if isinstance(details, dict) else None
    if cached is None:
        if cached_price is not None:
            return None
        cached = 0
    if type(cached) is not int or not 0 <= cached <= prompt:
        return None
    if cached and cached_price is None:
        return None
    return ((prompt-cached)*input_price + cached*(cached_price or 0) + output*output_price)/1e6

_BUDGET_LOCK = RLock()
_PENDING_SETTLEMENTS = {}

class Budget:
    def __init__(self, path, limit):
        path = Path(path)
        self.db = JsonStore(path)
        self.limit = limit

    def _totals(self):
        pending = _PENDING_SETTLEMENTS.get(self.db.path, {})
        costs = [
            pending.get(key, {}).get('cost', cost)
            for key, cost in self.db.select('usage', ('id', 'cost'))
        ]
        return sum(cost for cost in costs if cost is not None), costs.count(None)

    def admit(self):
        with _BUDGET_LOCK:
            spent, unknown = self._totals()
        if self.limit is not None and unknown:
            raise BudgetExceeded('Unknown billed cost blocks a finite campaign budget')
        if self.limit is not None and spent >= self.limit:
            raise BudgetExceeded('Campaign cost limit reached')
        return dict(known_cny=spent, unpriced_calls=unknown or 0)

    def reserve(self, key, amount):
        with _BUDGET_LOCK, self.db:
            spent, unknown = self._totals()
            if self.limit is not None and unknown:
                raise BudgetExceeded('Unknown billed cost blocks a finite campaign budget')
            if self.limit is not None and spent + amount > self.limit:
                raise BudgetExceeded('Campaign cost reservation would exceed limit')
            self.db.insert('usage', (key,amount,encoded(dict(status='reserved_or_unknown'))))

    def reserve_unpriced_smoke(self, key, limit):
        if self.limit is not None:
            raise BudgetExceeded('Unpriced requests cannot enforce a finite campaign budget')
        with _BUDGET_LOCK, self.db:
            _, count = self._totals()
            if count >= limit:
                raise ValueError('Unpriced smoke-call limit reached')
            self.db.insert('usage', (key,None,encoded(dict(status='unpriced_smoke_reserved'))))

    def reserve_authorized_unpriced(self, key):
        if self.limit is not None:
            raise BudgetExceeded('Unpriced requests cannot enforce a finite campaign budget')
        with _BUDGET_LOCK, self.db:
            self.db.insert('usage', (key,None,encoded(dict(status='user_authorized_unpriced_campaign'))))

    def _write_settlement(self, key, changes):
        with _BUDGET_LOCK, self.db:
            self.db.update('usage', changes, where=lambda row: row['id']==key)

    def _settle(self, key, changes):
        if not buffering():
            self._write_settlement(key, changes)
            return
        with _BUDGET_LOCK:
            path = self.db.path
            pending = _PENDING_SETTLEMENTS.setdefault(path, {})
            pending[key] = changes

        def commit():
            with _BUDGET_LOCK:
                self._write_settlement(key, changes)
                if pending.get(key) is changes:
                    del pending[key]
                if not pending:
                    _PENDING_SETTLEMENTS.pop(path, None)

        defer_response_commit(('usage', path, key), commit)

    def record_not_sent(self,key,evidence,archive_proofs):
        from harnessad.transport.openai_sdk import verified_not_sent
        if not verified_not_sent(evidence) or not isinstance(archive_proofs,dict) or not archive_proofs:
            raise FrozenCodeChanged('Known-not-sent accounting requires archived send evidence')
        value=dict(status='known_not_sent',usage_source='host_verified_no_model_post',
            prompt_tokens=0,completion_tokens=0,total_tokens=0,
            send_evidence=evidence,archive_proofs=archive_proofs)
        with _BUDGET_LOCK:
            row=self.db.select('usage', ('value',), where=lambda row: row['id']==key).fetchone()
            if row is None:raise FrozenCodeChanged('Known-not-sent reservation is missing')
            settled = _PENDING_SETTLEMENTS.get(self.db.path, {}).get(key, {})
            previous=json.loads(settled.get('value',row[0]))
            if previous.get('status')=='known_not_sent':
                if previous!=value:raise FrozenCodeChanged('Known-not-sent accounting evidence changed')
                return
            if previous.get('status') not in ('reserved_or_unknown','user_authorized_unpriced_campaign','unpriced_smoke_reserved'):
                raise FrozenCodeChanged('Cannot replace settled provider usage with not-sent accounting')
            self._settle(key, {'cost':0,'value':encoded(value)})

    def record(self, key, response, config):
        usage = response.get('usage', {})
        if 'prompt_tokens' not in usage or 'completion_tokens' not in usage:
            self._settle(key, {'value':encoded(dict(status='usage_unknown'))})
            return
        cost = usage_cost(usage, config)
        self._settle(key, {'cost':cost,'value':encoded(usage)})

class FlashClient:
    def __init__(self, config):
        self.config = deepcopy(config['api'])
        from harnessad.transport.context import ContextManager
        self.context_manager = ContextManager(config)
        self.budget = Budget(resolve(config['budget']['ledger']), config['budget']['limit_cny'])
        self.archive = RequestArchive(config)
        self.unpriced_smoke_calls = config['budget'].get('unpriced_smoke_call_limit',0)
        self.unpriced_campaign = config['budget'].get('allow_unpriced_campaign') is True
        if self.unpriced_campaign and not config['budget'].get('unpriced_authorization'):
            raise ValueError('Unpriced campaign mode requires recorded user authorization')

    def complete(self, messages, tools, request_id, *, tool_choice=None):
        return self.context_manager.complete(self, messages, tools, request_id, tool_choice=tool_choice)

    def _complete_transport(self, messages, tools, request_id, *, tool_choice=None):
        from harnessad.core.policy import validate_tool_contracts
        validate_tool_contracts(tools)
        from harnessad.core.prompt_language import messages_english
        messages_english(messages)
        cfg = self.config
        from harnessad.transport.preflight import connection_settings
        key, base = connection_settings(cfg)
        prices_known = cfg.get('input_cny_per_million') is not None and cfg.get('output_cny_per_million') is not None
        if not prices_known and not self.unpriced_smoke_calls and not self.unpriced_campaign:
            raise ValueError('Configure region-specific input/output prices before paid calls; unknown cost cannot enforce the campaign cap')
        self.budget.admit()
        from harnessad.transport.readonly import request_body,output_reservation_tokens
        body = request_body(cfg, messages, tools, tool_choice)
        from harnessad.transport.responses import ENDPOINT_SUFFIX,normalize_response
        request = urllib.request.Request(base.rstrip('/') + ENDPOINT_SUFFIX,
                  data=encoded(body).encode(), headers={'Content-Type': 'application/json',
                  'Authorization': 'Bearer ' + key, 'X-Request-ID': request_id})
        from harnessad.transport.openai_sdk import build_opener
        opener = build_opener()
        for attempt in range(cfg['retries'] + 1):
            import uuid
            billing_id = request_id+':'+str(attempt)+':'+uuid.uuid4().hex
            audit=self.archive.prepare(request,request_id,attempt,billing_id,secrets=(key,))
            try:
                if prices_known:
                    reservation = (len(encoded(body).encode())*reservation_input_price(cfg) +
                                   output_reservation_tokens(cfg)*cfg['output_cny_per_million'])/1e6
                    self.budget.reserve(billing_id,reservation)
                elif self.unpriced_campaign:
                    self.budget.reserve_authorized_unpriced(billing_id)
                else:
                    self.budget.reserve_unpriced_smoke(billing_id,self.unpriced_smoke_calls)
                value=normalize_response(audit.open_json(opener,request,cfg['timeout']))
                self.budget.record(billing_id, value, cfg)
                if not value.get('choices'):
                    raise ValueError('API returned no choices')
                return value
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == cfg['retries']:
                    raise http_failure(exc, audit, (key, base)) from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == cfg['retries']:
                    raise RuntimeError('API transport failed after retries') from None
            except BaseException as exc:
                audit.not_sent(exc)
                raise
            time.sleep(min(2 ** attempt, 8))
