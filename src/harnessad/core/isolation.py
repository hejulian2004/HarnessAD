from collections import defaultdict

from harnessad.core.common import digest

def keys(row):
    result=set()
    def add(kind,value):
        if value is not None and value!='':
            if not isinstance(value,str):raise ValueError('Lineage identities must be strings')
            result.add((kind,value))
    add('task',row.get('id'))
    for view in [row]+row.get('views',[]):
        for field in ('object_id','parent_object_id'):
            add('object',view.get(field))
        aliases=view.get('original_object_ids',[])
        if not isinstance(aliases,list):raise ValueError('Object aliases must be a list')
        for value in aliases:add('object',value)
        for field in ('sha256','image_sha256','parent_image_sha256','original_image_sha256'):
            add('file',view.get(field))
        for field in ('pixel_sha256','parent_pixel_sha256','original_pixel_sha256'):
            add('pixels',view.get(field))
    return result

def fingerprints(row):
    retained=row.get('host_lineage',[])
    if not isinstance(retained,list) or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v) for v in retained):
        raise ValueError('Invalid host-only lineage fingerprints')
    return set(retained)|{digest([kind,value]) for kind,value in keys(row)}

def components(rows):
    rows=list(rows);parents=list(range(len(rows)));seen={}
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,row in enumerate(rows):
        for key in keys(row):
            if key in seen:
                a,b=find(i),find(seen[key]);parents[max(a,b)]=min(a,b)
            else:seen[key]=i
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[find(i)].append(row)
    return list(groups.values())

def assert_roles(roles,inventory=()):
    membership=defaultdict(set)
    for role,rows in roles.items():
        for row in rows:membership[row['id']].add(role)
    groups=components(list(inventory)+[r for rows in roles.values() for r in rows])
    for group in groups:
        touched=set().union(*(membership[r.get('id')] for r in group))
        if len(touched)>1:raise ValueError('Private/source/target lineage overlap across roles: '+', '.join(sorted(touched)))
    return dict(protocol='physical_lineage_roles_v1',roles={k:len(v) for k,v in roles.items()},
        components=len(groups),inventory_rows=len(inventory),independent_support_increased=False)

def group_ids(rows):
    return {r['id']:digest(sorted({x['id'] for x in group})) for group in components(rows) for r in group}
