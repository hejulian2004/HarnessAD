import json
from pathlib import Path
from harnessad.core.common import contained, digest, read_json, write_json
from harnessad.core.prompt_language import english, descriptions_english

PROGRAM_NAME_PATTERN = r'^custom_[a-z][a-z0-9_]{0,40}$'

def validate_tool_overrides(overrides):
    if not isinstance(overrides, dict):
        raise ValueError('skills.tool_overrides must map tool names to description strings')
    for name, description in overrides.items():
        if name in {'search_knowledge','search_conflict_cases','read_conflict_case'}:
            raise ValueError('Retrieval tools are unavailable in this inspection package')
        if not isinstance(name, str) or not name:
            raise ValueError('skills.tool_overrides keys must be tool names')
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f'skills.tool_overrides.{name} must be a nonempty string; '
                             'use {"'+name+'": "description"}, not a nested description object')
        english(description,'Tool override')

def validate_tool_contracts(tools):
    if not isinstance(tools, list):
        raise ValueError('API tools must be a list')
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f'API tools[{index}] must be an object')
        if tool.get('type') != 'function':
            continue
        function = tool.get('function')
        if not isinstance(function, dict):
            raise ValueError(f'API tools[{index}].function must be an object')
        if function.get('name') in {'search_knowledge','search_conflict_cases','read_conflict_case'}:
            raise ValueError('Retrieval tools are unavailable in this inspection package')
        if 'description' in function and not isinstance(function['description'], str):
            raise ValueError(f'API tools[{index}].function.description must be a string')
        descriptions_english(function)

def validate_skills(value):
    from harnessad.inspection.tools import TOOLS
    if not isinstance(value, dict):
        raise ValueError('Skills must be a JSON object')
    validate_tool_overrides(value.get('tool_overrides', {}))
    if set(value)-{'skills','tool_overrides','tool_programs','training_recipe','routing'}:
        raise ValueError('Policy attempted to modify protected runtime settings')
    for name in ('skills',):
        for entry in value.get(name,[]):
            if not isinstance(entry,dict) or not all(k in entry for k in ('name','when','instruction','evidence')):
                raise ValueError('Skills need scoped instructions and evidence references')
            for key in ('name','when','instruction'):english(entry[key],'Skill '+key)
    import re
    from jsonschema import Draft202012Validator
    custom = set()
    for program in value.get('tool_programs',[]):
        if not isinstance(program,dict) or set(program) != {'name','description','parameters','steps'}:
            raise ValueError('Declarative tool program needs name, description, parameters and steps')
        if not isinstance(program['name'],str) or not re.fullmatch(PROGRAM_NAME_PATTERN,program['name']):
            raise ValueError('Declarative tool program name must match '+PROGRAM_NAME_PATTERN)
        if program['name'] in custom or not 1 <= len(program['steps']) <= 8:
            raise ValueError('Duplicate or oversized tool program')
        if not isinstance(program['description'], str) or not program['description'].strip():
            raise ValueError('Declarative tool program description must be a nonempty string')
        english(program['description'],'Program description')
        Draft202012Validator.check_schema(program['parameters'])
        for step in program['steps']:
            if set(step) != {'tool','arguments'} or step['tool'] not in set(TOOLS)-{'submit_inspection'}:
                raise ValueError('Tool program cannot submit or recurse')
        custom.add(program['name'])
    unknown_overrides=set(value.get('tool_overrides',{}))-(set(TOOLS)|custom)
    if unknown_overrides:
        raise ValueError('Tool guidance references unregistered tools: '+', '.join(sorted(unknown_overrides))+
            '. tool_programs replaces the complete parent program list. Include every parent program you intend '
            'to retain alongside new programs, or explicitly replace tool_overrides to remove guidance for '
            'programs you intentionally remove. Read the parent tools component before revising. '
            'Registered program names in this proposal: '+', '.join(sorted(custom)))
    enabled = value.get('routing',{}).get('enabled_tools')
    if enabled is not None and (not isinstance(enabled,list) or set(enabled)-(set(TOOLS)|custom)):
        raise ValueError('Unknown routed tools')
    recipe = value.get('training_recipe',{})
    if set(recipe)-{'capacity','steps','learning_rate','feature_mode','crop_size','margin'}:
        raise ValueError('Unsupported training recipe field')
    for key in ('capacity','steps','crop_size'):
        if key in recipe and (not isinstance(recipe[key],int) or not 1 <= recipe[key] <= 100000):
            raise ValueError('Invalid training recipe budget')
    if 'feature_mode' in recipe and recipe['feature_mode'] not in ('original','clean_crop'):
        raise ValueError('Unknown feature mode')
    if 'learning_rate' in recipe and not 0 < recipe['learning_rate'] <= .01:
        raise ValueError('Invalid learning rate')
    if 'margin' in recipe and (not isinstance(recipe['margin'],int) or not 0<=recipe['margin']<=128):
        raise ValueError('Invalid normal-region boundary margin')

def validate_proposal(proposal):
    if not isinstance(proposal,dict):
        raise ValueError('Change manifest must be a JSON object')
    for field in ('summary','evidence','root_cause','predicted_fixes','predicted_regressions','files'):
        if field not in proposal:
            raise ValueError('Incomplete observable change manifest')
    for key in ('summary','root_cause'):
        if not isinstance(proposal[key],str) or not proposal[key].strip():
            raise ValueError('Summary and root cause must be nonempty strings')
    for key in ('evidence','predicted_fixes','predicted_regressions'):
        if not isinstance(proposal[key],list) or not all(isinstance(v,str) for v in proposal[key]):
            raise ValueError('Evidence and predictions must be lists of sample ID strings')
    if not isinstance(proposal['files'],dict):
        raise ValueError('Files must map editable filenames to full replacement text')
    if not proposal['evidence'] or not proposal['files']:
        raise ValueError('Change needs evidence and at least one edited component')
    if set(proposal['files'])-{'system.md','skills.json'}:
        raise ValueError('Proposal attempted to edit protected components')
    if 'skills.json' in proposal['files']:
        validate_skills(json.loads(proposal['files']['skills.json']))
    if 'system.md' in proposal['files']:english(proposal['files']['system.md'],'System policy')
    for content in proposal['files'].values():
        if not isinstance(content,str) or not content.strip():
            raise ValueError('Editable files cannot be empty')

def apply_proposal(parent, proposal, output):
    import shutil
    validate_proposal(proposal)
    output = Path(output)
    if output.exists():
        raise ValueError('Candidate workspace already exists')
    shutil.copytree(parent,output)
    for name,content in proposal['files'].items():
        contained(output,name).write_text(content)
    write_json(output.parent/(output.name+'.change.json'),dict(proposal,change_id=digest(proposal)))
    return output
