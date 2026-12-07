from copy import deepcopy
import json
import re
from harnessad.core.common import FrozenCodeChanged,digest,encoded

PROTOCOL='task_local_resource_aliases_v1'
OPAQUE={'model_id','category_id','name','task_id','request_id','call_id','tool_call_id','path','file','url','sha256','identity'}

def enabled(config):
    value=config.get('inspection_resource_aliases',False)
    if type(value) is not bool:raise ValueError('inspection_resource_aliases must be boolean')
    return value

def letters(index):
    result='';index+=1
    while index:index,remainder=divmod(index-1,26);result=chr(97+remainder)+result
    return result

class ResourceAliases:
    def __init__(self,episode):
        self.episode=episode;self.db=episode.db
        self.load()

    def load(self):
        self.forward={};self.reverse={};self.entries=[]
        for saved_alias,saved_resource,raw in self.db.select('resource_aliases', ('alias','resource_id','value'), order=('seq',)):
            value=json.loads(raw)
            if value.get('alias')!=saved_alias or value.get('resource_id')!=saved_resource or value.get('protocol')!=PROTOCOL:raise ValueError('Resource alias record is inconsistent')
            alias=value['alias'];resource=value['resource_id']
            row=self.db.select('resources', ('value',), where=lambda row: row['id']==resource).fetchone()
            if not row or json.loads(row[0])['kind']!=value['kind'] or resource in self.forward or alias in self.reverse:
                raise FrozenCodeChanged('Resource alias membership changed')
            ordinal=sum(e['kind']==value['kind'] for e in self.entries)
            if value['ordinal']!=ordinal or alias!=value['kind']+'_'+letters(ordinal):
                raise FrozenCodeChanged('Resource alias order changed')
            self.forward[resource]=alias;self.reverse[alias]=resource;self.entries.append(value)
        for raw, in self.db.select('events', ('value',), where=lambda row: row['kind']=='resource_alias_snapshot', order=('seq',)):
            snapshot=json.loads(raw)
            if snapshot:
                if snapshot.get('protocol')!=PROTOCOL or snapshot.get('entries')!=self.entries[:len(snapshot.get('entries',[]))]:
                    raise FrozenCodeChanged('Previously sent resource alias mapping changed')

    def _allocate(self,resource):
        if resource in self.forward:return self.forward[resource]
        row=self.db.select('resources', ('value',), where=lambda row: row['id']==resource).fetchone()
        if row is None:return resource
        kind=json.loads(row[0])['kind'];ordinal=sum(e['kind']==kind for e in self.entries);alias=kind+'_'+letters(ordinal)
        if self.db.select('resources', ('id',), where=lambda row: row['id']==alias).fetchone() or alias in self.reverse:raise FrozenCodeChanged('Resource alias collides with an existing identifier')
        value=dict(protocol=PROTOCOL,alias=alias,resource_id=resource,kind=kind,ordinal=ordinal);value['identity']=digest(value)
        with self.db:self.db.insert('resource_aliases', (alias,resource,encoded(value)), ('alias','resource_id','value'))
        self.entries.append(value);self.forward[resource]=alias;self.reverse[alias]=resource
        return alias

    def resolve(self,key):
        self.load()
        return self.reverse.get(key,key)

    def snapshot(self):
        from harnessad.core.common import read_json
        value=dict(protocol=PROTOCOL,episode_identity=digest(read_json(self.episode.folder/'identity.json')),entries=deepcopy(self.entries))
        return dict(value,identity=digest(value))

    def _text(self,text,direction,key=None):
        if key in OPAQUE:return text
        try:
            value=json.loads(text)
            if isinstance(value,(dict,list)):return encoded(self._walk(value,direction))
        except (ValueError,TypeError):pass
        if direction=='out':
            if re.fullmatch(r'[a-z_]+_[0-9a-f]{24}',text):return self._allocate(text)
            candidates=re.findall(r'(?<![\w/.-])[a-z_]+_[0-9a-f]{24}(?![\w/.-])',text)
            for resource in candidates:self._allocate(resource)
            mapping=self.forward
        else:mapping=self.reverse
        if not mapping:return text
        pattern=r'(?<![\w/.-])(?:'+'|'.join(re.escape(k) for k in sorted(mapping,key=len,reverse=True))+r')(?![\w/.-])'
        return re.sub(pattern,lambda match:mapping[match.group()],text)

    def _walk(self,value,direction,key=None):
        if isinstance(value,dict):
            if value.get('type')=='image_url':return deepcopy(value)
            result={}
            for k,v in value.items():
                newkey=self._text(k,direction) if isinstance(k,str) else k
                if newkey in result:raise FrozenCodeChanged('Resource aliases collapse distinct mapping keys')
                result[newkey]=(deepcopy(v) if k=='id' and value.get('type')=='function' and 'function' in value else self._walk(v,direction,k))
            return result
        if isinstance(value,list):return [self._walk(v,direction,key) for v in value]
        if isinstance(value,str):return self._text(value,direction,key)
        return value

    def to_wire(self,messages):
        self.load();return self._walk(messages,'out')

    def from_wire(self,response):
        self.load();return self._walk(response,'in')
