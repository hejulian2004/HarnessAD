from pathlib import Path
from urllib.parse import quote

def jobs_root(output):
    path = Path(output).resolve() / 'dino_cache' / 'jobs'
    path.mkdir(parents=True, exist_ok=True)
    return path

def task_folder(config):
    output = config.get('_managed_output')
    if output is None:
        output = Path(config['online_reference_bank']['store']).parents[1]
    task = config['_managed_task_number']
    return jobs_root(output) / f'task-{task:08d}'

def detector_job(config, model_id, image, revision):
    call = quote(str(config.get('_managed_tool_number', '1')), safe='')
    folder = task_folder(config) / f'call-{call}' / f'revision-{revision}' / quote(model_id, safe='')
    folder /= quote(Path(image).name, safe='')
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def feature_job(asset):
    if '_managed_task_number' not in asset:
        return None
    view = quote(str(asset.get('_managed_view_number', 0)), safe='')
    folder = task_folder(asset) / 'memory' / f'view-{view}'
    folder.mkdir(parents=True, exist_ok=True)
    return folder
