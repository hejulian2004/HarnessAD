from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import json

from harnessad.core.common import FrozenCodeChanged
from harnessad.core.prompt_templates import load_prompt

DEFAULT = {
    'enabled': True,
    'single_view': {'max_turns': 16, 'max_tool_calls': 12, 'max_crops': 4},
    'multi_view': {'max_turns': 24, 'max_tool_calls': 20, 'max_crops': 8},
}
PROTOCOL = 'detection_budget_v2'
_CROP_COST = {'crop': 1, 'compare': 2}

def validate_config(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT) or type(value['enabled']) is not bool:
        raise ValueError('Invalid detection_budget configuration')
    for profile in ('single_view', 'multi_view'):
        limits = value[profile]
        if not isinstance(limits, dict) or set(limits) != set(DEFAULT[profile]):
            raise ValueError('Invalid detection budget profile')
        for name, minimum in (('max_turns', 1), ('max_tool_calls', 0), ('max_crops', 0)):
            if type(limits[name]) is not int or limits[name] < minimum:
                raise ValueError('Detection limits must be finite nonnegative integers')
    return value

def enabled(config):
    value = config.get('detection_budget')
    return value is not None and validate_config(value)['enabled']

class DetectionLimitExceeded(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

class DetectionBudget:
    def __init__(self, config, sample, episode, state):
        self.episode, self.state = episode, state
        self.profile = 'multi_view' if sample.get('views') else 'single_view'
        base = deepcopy(validate_config(config['detection_budget'])[self.profile])
        from harnessad.models.online_memory import enabled as online_enabled
        if online_enabled(config):
            original_views=1+len(sample.get('views',[]))
            minimum_tools=2*(1+2*original_views)+2*base['max_crops']
            base['max_tool_calls']=max(base['max_tool_calls'],minimum_tools)
        for field in ('max_turns', 'max_tool_calls'):
            if config.get(field) is not None:
                base[field] = min(base[field], config[field])
        self.limits = base
        saved = state.get('detection_budget')
        if saved is None and (state['turn'] or state['tool_calls']):
            raise FrozenCodeChanged('Cannot attach a new budget to an existing unversioned trajectory')
        self.data = deepcopy(saved) if saved is not None else dict(protocol=PROTOCOL, profile=self.profile,
            limits=deepcopy(base), used_tools=0, used_crops=0)
        self.validate_snapshot(self.data)
        self.stack = []
        self.sync()

    def sync(self):
        self.state['detection_budget'] = deepcopy(self.data)
        self.state['tool_calls'] = self.data['used_tools']

    def restore(self, value):
        self.validate_snapshot(value)
        if value['used_tools'] < self.data['used_tools'] or value['used_crops'] < self.data['used_crops']:
            raise FrozenCodeChanged('Cached tool cannot rewind detection budget usage')
        self.data = deepcopy(value)
        self.sync()

    def validate_snapshot(self, value):
        if (not isinstance(value,dict) or set(value)!={'protocol','profile','limits','used_tools','used_crops'} or
                value['protocol']!=PROTOCOL or value['profile']!=self.profile or value['limits']!=self.limits):
            raise FrozenCodeChanged('Inspection budget identity changed')
        for key, limit in (('used_tools','max_tool_calls'),('used_crops','max_crops')):
            if type(value.get(key)) is not int or not 0 <= value[key] <= self.limits[limit]:
                raise FrozenCodeChanged('Invalid persisted detection usage')

    def snapshot(self):
        return deepcopy(self.data)

    def feedback(self):
        limits = self.data['limits']
        return dict(profile=self.profile, limits=deepcopy(limits),
            used=dict(model_calls=self.state['turn'], tool_calls=self.data['used_tools'], crops=self.data['used_crops']),
            remaining=dict(model_calls=max(0, limits['max_turns']-self.state['turn']),
                tool_calls=max(0, limits['max_tool_calls']-self.data['used_tools']),
                crops=max(0, limits['max_crops']-self.data['used_crops'])))

    def instructions(self):
        return load_prompt('detection/operation_budget.txt').format(**self.data['limits'])

    def notice(self):
        f = self.feedback()
        return (f'Execution budget: {f["remaining"]["model_calls"]} model calls remaining including this one; '
            f'{f["remaining"]["tool_calls"]} tool operations and {f["remaining"]["crops"]} crops remaining. '
            f'Budget status: {json.dumps(f)}. On the last model round call submit_inspection alone. '
            'This accounting notice is not visual evidence.')

    def check(self, tools, crops):
        if self.data['used_tools']+tools > self.data['limits']['max_tool_calls']:
            raise DetectionLimitExceeded('tool_call_budget_exhausted',
                f'Tool-operation budget exceeded; this operation needs {tools}. Submit from existing evidence.')
        if self.data['used_crops']+crops > self.data['limits']['max_crops']:
            raise DetectionLimitExceeded('crop_budget_exhausted',
                f'Crop budget exceeded; this operation needs {crops} crops. Reuse existing images or submit an inspection.')

    @contextmanager
    def operation(self, executor, name, args):
        passthrough = any(n == name and a is args for n, a in self.stack)
        if not passthrough and name != 'submit_inspection':
            if name=='detect' and isinstance(args,dict) and 'image_id' not in args:
                from harnessad.inspection.detector_batch import cost
                self.check(cost(executor,args),0)
            elif name=='detect_crop':
                self.check(2,1)
            elif name=='select_memory_category':
                from harnessad.models.visual_categories import enabled as visual_enabled
                self.check(1 if visual_enabled(executor.config) else 1+2*len(executor.roots),0)
                self.data['used_tools']+=1;self.sync();self.episode.checkpoint(self.state)
            elif name in executor.programs:
                steps = executor.programs[name]['steps']
                self.check(len(steps), sum(_CROP_COST.get(s['tool'],0) for s in steps))
            else:
                tools, crops = 1, _CROP_COST.get(name,0)
                self.check(tools, crops)
                self.data['used_tools'] += tools
                self.data['used_crops'] += crops
                self.sync()
                self.episode.checkpoint(self.state)
        self.stack.append((name, args))
        try:
            yield
        finally:
            self.stack.pop()

def budgeted(function):
    @wraps(function)
    def execute(self, name, args):
        budget = getattr(self, 'detection_budget', None)
        if budget is None:
            return function(self, name, args)
        with budget.operation(self, name, args):
            return function(self, name, args)
    return execute
