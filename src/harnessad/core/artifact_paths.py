from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path,PurePosixPath
import re
from urllib.parse import quote

from harnessad.core.common import FrozenCodeChanged,digest,encoded,immutable_json,read_json
from harnessad.core.file_integrity import verify_file,IMMUTABLE_FILES
from harnessad.core.managed_runtime import managed as managed_experiment

PROTOCOL='run_relative_episode_resources_v1'
LAYOUT='resource_layout.json'
FIELDS={'protocol','owner_kind','run_root','episode_directory','episode_identity','task_id','identity'}

def safe_segment(value):
    if not isinstance(value,str) or not value:raise ValueError('Artifact path components must be explicit nonempty IDs')
    result=quote(value,safe='-_.')
    if result in ('.','..') or result.upper() in {'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]}:
        result='id_'+result
    if len(result)>180:result=result[:140]+'_'+digest(value)[:32]
    return result

def _sealed(value):
    return value

def _signature(path):
    stat=Path(path).stat()
    return (os.getpid(),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_mode)

@lru_cache(maxsize=2048)
def _layout_metadata(filename,layout_signature,identity_file,identity_signature):
    try:value=_sealed(read_json(filename));identity=read_json(identity_file)
    except (OSError,ValueError,TypeError) as exc:raise FrozenCodeChanged('Resource layout metadata is unreadable') from exc
    if (set(value)!=FIELDS or value.get('protocol')!=PROTOCOL or value.get('owner_kind') not in ('campaign','standalone') or
            not isinstance(value.get('run_root'),str) or not isinstance(identity,dict)):
        raise FrozenCodeChanged('Unknown registered resource layout')
    task=identity.get('sample_id')
    if value['owner_kind']=='campaign' and (not isinstance(task,str) or not task):
        raise FrozenCodeChanged('Campaign resource layout lacks its task identity')
    return value

@lru_cache(maxsize=16384)
def _resource_identity(metadata):
    value=json.loads(metadata)
    return value['kind']+'_'+digest(value)[:24]

def ensure_resource_layout(folder,identity,*,run_root=None):
    folder=Path(folder).resolve()
    from harnessad.transport.api_archive import _SCOPE
    scope=_SCOPE.get();managed=scope.get('agent')=='detection/inspection' and bool(scope.get('root'))
    if (folder/LAYOUT).exists():
        existing=read_resource_layout(folder)
        return existing
    if run_root is not None:
        root=Path(run_root).resolve();owner='campaign' if root!=folder else 'standalone'
    elif managed:
        archive=Path(scope['root']);root=archive.parent;owner='campaign'
        if (not archive.is_absolute() or archive.name != 'api_requests' or archive.resolve() != archive or (scope.get('stage_path') != str(folder))):
            raise FrozenCodeChanged('Resource layout requires the current host-scoped task')
    else:root=folder;owner='standalone'
    if not root.is_absolute() or root.resolve()!=root or not folder.is_relative_to(root):
        raise FrozenCodeChanged('Episode resource root is outside its current run')
    task=identity.get('sample_id')
    if not isinstance(task,str) or not task:
        if owner!='standalone':raise FrozenCodeChanged('Campaign resource layout requires a task identity')
        task='episode_'+digest(identity)[:24]
    value=dict(protocol=PROTOCOL,owner_kind=owner,run_root=str(root),episode_directory=folder.relative_to(root).as_posix(),
        episode_identity=folder.name if managed_experiment() else digest(identity),task_id=task)
    value['identity'] = folder.name if managed_experiment() else digest(value)
    immutable_json(folder/LAYOUT,value)
    return read_resource_layout(folder)

def read_resource_layout(folder):
    folder=Path(folder).resolve();path=folder/LAYOUT
    if managed_experiment():
        return read_json(path)
    identity=folder/'identity.json'
    if path.is_symlink() or not path.is_file() or identity.is_symlink() or not identity.is_file():
        raise FrozenCodeChanged('Current registered resources require resource_layout.json and their immutable identity')
    value=_layout_metadata(str(path),_signature(path),str(identity),_signature(identity))
    root=Path(value['run_root'])
    if (not root.is_absolute() or root.resolve()!=root or not folder.is_relative_to(root) or
            value['episode_directory']!=folder.relative_to(root).as_posix() or
            (value['owner_kind']=='standalone' and root!=folder)):
        raise FrozenCodeChanged('Registered resource owner or episode identity changed')
    return deepcopy(value)

def _relative(value):
    if not isinstance(value,str) or not value or '\\' in value or '\x00' in value:
        raise FrozenCodeChanged('Registered resource requires a canonical run-relative path')
    path=PurePosixPath(value)
    if (path.is_absolute() or str(path)!=value or any(part in ('.','..') for part in path.parts) or
            not path.parts or path.parts[0] not in ('images','heatmaps')):
        raise FrozenCodeChanged('Registered resource path is outside the current artifact layout')
    return path

def resource_file(folder,record):
    layout=read_resource_layout(folder);root=Path(layout['run_root']);relative=_relative(record.get('path'))
    path=root.joinpath(*relative.parts)
    if not path.is_relative_to(root) or path.resolve()!=path or path.is_symlink():
        raise FrozenCodeChanged('Registered resource path escaped its run root')
    return path

def materialize_resource(folder,record):
    if not isinstance(record,dict) or not isinstance(record.get('kind'),str):raise FrozenCodeChanged('Invalid registered resource metadata')
    if not managed_experiment():
        expected=_resource_identity(encoded({key:item for key,item in record.items() if key not in ('id','path')}))
        if record.get('id')!=expected:raise FrozenCodeChanged('Registered resource content/frame identity changed')
    path=resource_file(folder,record)
    if not managed_experiment():
        verify_file(path,record.get('sha256'),cache=IMMUTABLE_FILES)
    result=deepcopy(record);result['path']=str(path)
    return result

def resource_target(folder,kind,metadata,checksum,suffix,*,placement=None):
    layout=read_resource_layout(folder);root=Path(layout['run_root'])
    if managed_experiment():
        directory = 'heatmaps' if kind in ('heatmap', 'valid') or metadata.get('display') == 'heatmap_overlay' else 'images'
        relative = (Path(directory) / Path(folder).name / (checksum + suffix)).as_posix()
        return root / relative, relative
    if not re.fullmatch('[0-9a-f]{64}',checksum) or suffix not in ('.png','.npy'):
        raise ValueError('Artifact payload needs an exact content SHA and supported suffix')
    thermal=kind in ('heatmap','valid') or kind=='image' and metadata.get('display')=='heatmap_overlay'
    if thermal:
        if placement is None:
            if layout['owner_kind']!='standalone':raise ValueError('Detector artifacts require explicit view, model and call attribution')
            placement=dict(view_root=metadata.get('root_id') or 'standalone',model_id=metadata.get('model_id') or 'standalone',
                call_id='standalone_'+checksum[:24])
        if not isinstance(placement,dict) or set(placement)!={'view_root','model_id','call_id'}:
            raise ValueError('Detector artifact placement requires view_root, model_id and call_id')
        directory=Path('heatmaps')/safe_segment(layout['task_id'])/safe_segment(placement['view_root'])/safe_segment(placement['model_id'])/safe_segment(placement['call_id'])
    else:
        directory=Path('images')/safe_segment(layout['task_id'])/digest(layout['episode_directory'])[:16]
    relative=(directory/(safe_segment(kind)+'-'+checksum+suffix)).as_posix()
    _relative(relative)
    path=root/relative
    if path.resolve()!=path:raise FrozenCodeChanged('Artifact destination contains a symlink')
    return path,relative
