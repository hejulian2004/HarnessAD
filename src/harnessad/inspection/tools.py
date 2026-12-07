from copy import deepcopy
import math
import time
import uuid
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from jsonschema import validate
from harnessad.core.common import encoded, digest, read_json
from harnessad.core.prompt_templates import load_prompt
from harnessad.inspection.detection_budget import budgeted

def obj(properties, required=None):
    return dict(type='object', properties=properties, required=list(properties) if required is None else required,
                additionalProperties=False)

FINAL_JUDGMENTS = ('normal', 'anomalous')
FINAL_DECISION_PROTOCOL = 'binary_inspection_v1'
FINAL_DECISION_CONTRACT = load_prompt('detection/final_decision_contract.txt') + ' '

def validate_final_judgment(final):
    if not isinstance(final, dict) or final.get('judgment') not in FINAL_JUDGMENTS:
        raise ValueError('Final inspection judgment must be normal or anomalous; '
                         'record evidence limitations in explanation, not an uncertain final class')
    if 'experience_usage' in final:
        raise ValueError('Experience usage is unavailable in this inspection package')
    return final

TEXT = dict(type='string')
BOX = dict(type='array', items=dict(type='number'), minItems=4, maxItems=4)
POINT = dict(type='array', items=dict(type='number'), minItems=2, maxItems=2)
REASON = dict(type='string', minLength=1, maxLength=1000)
TOOLS = {
    'crop': ('Inspect a crop of an actual registered image; coordinates are in that image.',
             obj(dict(image_id=TEXT, box=BOX, reason=REASON), required=['image_id', 'box'])),
    'enhance': ('Display contrast or edge enhancement; this does not create normal evidence.',
                obj(dict(image_id=TEXT, method=dict(enum=['contrast','edges','autocontrast'])))),
    'measure': ('Euclidean pixel distance and angle in the selected image; no physical units.',
                obj(dict(image_id=TEXT, p1=POINT, p2=POINT))),
    'compare': ('Compare two selected regions from the same image; neither is assumed normal.',
                obj(dict(image_id=TEXT, box_a=BOX, box_b=BOX))),
    'texture': ('Measure windowed frequency and local texture variation, not a defect verdict.',
                obj(dict(image_id=TEXT, box=BOX))),
    'detect': ('Run an eligible registered detector (AnomalyVFM or AnomalyDINO) on a registered full image or crop. '
               'Omit image_id to inspect all owned original views. Supply one registered image_id to inspect only that view. '
               'Optionally record a concise selection reason.',
               obj(dict(image_id=TEXT, model_id=TEXT, reason=REASON), required=['model_id'])),
    'detect_crop': ('Crop registered RGB at bbox coordinates, then perform a NEW detector forward. Returns crop RGB and its own heatmap/score, not a crop of an earlier heatmap. Costs one crop and two primitive operations.',
                    obj(dict(image_id=TEXT, model_id=TEXT, bbox=BOX, reason=REASON), required=['image_id', 'model_id', 'bbox'])),
    'submit_inspection': ('Submit the binary normal or anomalous diagnosis using actual evidence; describe uncertainty in explanation; localization may be empty.',
                          obj(dict(judgment=dict(enum=list(FINAL_JUDGMENTS)), explanation=TEXT,
                              evidence_ids=dict(type='array',items=TEXT,minItems=1),
                              findings=dict(type='array', items=obj(dict(root_image_id=TEXT, box=BOX, description=TEXT)))),required=['judgment','explanation','evidence_ids','findings'])),
    'describe_memory_object': ('Describe current RGB shape, structure and visible appearance before seeing memory categories. Do not use dataset labels or defect status as a category.',
                               obj(dict(description=TEXT))),
    'list_memory_categories': ('Browse the frozen visual-category directory. Optional query is a literal keyword filter, not semantic search; no matches returns the full directory. Inspect candidate representative RGB before deciding reuse or creating a new category.',
                               obj(dict(offset=dict(type='integer',minimum=0),query=dict(type='string',description='Optional literal keyword or short phrase. Omit to browse the complete directory.')),required=[])),
    'read_memory_representatives': ('Read at most two registered category RGB examples from independent objects. No arbitrary paths.',
                                    obj(dict(category_id=TEXT))),
    'select_memory_category': ('Bind a visual category, with a compatibility reason. Reuse requires representative RGB inspection.',
                               obj(dict(category_id=TEXT,name=TEXT,description=TEXT,reason=TEXT),required=[])),
}
TOOLS['submit_inspection'][1]['properties'].update(
    category_id=TEXT,rgb_fallback=dict(type='boolean'),
    views=dict(type='array',minItems=1,items=obj(dict(root_image_id=TEXT,judgment=dict(enum=list(FINAL_JUDGMENTS)),boxes=dict(type='array',items=BOX)))),
    detector_reviews=dict(type='array',items=obj(dict(heatmap_id=TEXT,accepted=dict(type='boolean'),reason=TEXT,
        rejection_reason=dict(type='string',enum=['spatial_misalignment','unstructured_visual_mismatch','impossible_visual_correspondence'],
            description='Provide an observable mismatch code only when accepted is false. Omit this field when accepted is true.')),
        required=['heatmap_id','accepted','reason'])))

def submission_schema(select_heatmap, *, paper=False):
    schema = TOOLS['submit_inspection'][1]
    if not select_heatmap and not paper:
        return schema
    schema = deepcopy(schema)
    if paper:
        confidence = dict(type='number', minimum=0.0, maximum=1.0,
                          description='Degree of confidence in the submitted binary judgment')
        schema['properties']['confidence'] = confidence
        schema['required'].append('confidence')
        schema['properties']['explanation']['minLength'] = 1
        schema['properties']['rgb_fallback'] = dict(type='boolean', enum=[False])
        schema['required'].append('detector_reviews')
        views = schema['properties']['views']['items']
        views['properties']['confidence'] = confidence
        views['properties']['boxes']['description'] = ('At least one anomaly box [x1,y1,x2,y2] in the original image for '
                                                        'an anomalous view. Use an empty list for a normal view.')
        views['required'].append('confidence')
        schema['properties']['findings']['description'] = ('Exactly one finding for each per-view anomaly box, using '
                                                         'the same original view ID and pixel coordinates.')
    schema['properties']['selected_heatmaps'] = dict(
        type='object', minProperties=1, additionalProperties=dict(type='string', minLength=1),
        description=('Map each original image to one accepted, delivered full-image heatmap ID. If you judge a '
                     'view anomalous after conflicting or unavailable initial DINO/VFM votes, choose the map that '
                     'best matches anomaly regions confirmed in raw RGB crops. Other anomalous views select an '
                     'eligible map with the highest image_score. A normal view uses the best visual fit.'
                     if paper else 'Map each original image ID to one full-image detector heatmap ID whose overlay you saw.'))
    schema['required'].append('selected_heatmaps')
    return schema

def schemas(skills=None, enabled=None, *, select_heatmap=False, paper=False):
    from harnessad.core.policy import validate_tool_overrides, validate_tool_contracts
    descriptions = (skills or {}).get('tool_overrides', {})
    validate_tool_overrides(descriptions)

    def tool_description(name, description):
        if paper and name == 'detect':
            description = ('Run an eligible detector from the task catalog when a heatmap can clarify the '
                           'visual evidence. Use the exact registered model ID. Supply an image_id for one '
                           'view, or omit it to inspect all eligible original views.')
        if paper and name == 'submit_inspection':
            description = ('Submit an evidence-based binary diagnosis for every original view. Include one or more '
                           'original-image anomaly boxes on each anomalous view and exactly one matching finding '
                           'for each box. Keep boxes empty on normal views.')
        return description + ('\nUsage guidance: ' + descriptions[name] if name in descriptions else '')

    result = [dict(type='function', function=dict(name=name, description=tool_description(name, description),
                  parameters=submission_schema(select_heatmap, paper=paper) if name=='submit_inspection' else schema))
            for name,(description,schema) in TOOLS.items()
            if enabled is None or name in enabled or name == 'submit_inspection']
    for program in (skills or {}).get('tool_programs',[]):
        if enabled is None or program['name'] in enabled:
            result.append(dict(type='function',function=dict(name=program['name'],description=program['description']+('\nUsage guidance: '+descriptions[program['name']] if program['name'] in descriptions else ''),
                                                             parameters=program['parameters'])))
    validate_tool_contracts(result)
    return result

def effective_tool_names(config, skills, *, collection=False):
    enabled=skills.get('routing',{}).get('enabled_tools')
    allowed={tool['function']['name'] for tool in schemas(skills,enabled)}
    from harnessad.models.online_memory import enabled as online_enabled
    from harnessad.models.visual_categories import enabled as visual_enabled
    from harnessad.inspection.visual_category_session import TOOLS as visual_tools
    if online_enabled(config):allowed|={'list_memory_categories','select_memory_category','detect','detect_crop'}
    else:allowed-={'list_memory_categories','select_memory_category'}
    if 'paper_memory' in config and not visual_enabled(config):
        allowed -= visual_tools | {'list_memory_categories', 'select_memory_category'}
    elif online_enabled(config) and visual_enabled(config):allowed|=visual_tools
    else:allowed-=visual_tools
    return allowed

def check_model_id(config,sample,model):
    if model not in config.get('assets',{}):
        from harnessad.inspection.routing import detector_catalog
        choices=[row['model_id'] for row in detector_catalog(config,sample,include_unselected=True)]
        raise ValueError('Unknown detector model_id '+repr(model)+'; use an exact registered model_id from '+repr(choices)+', not a family name')

def box_checked(box, shape):
    if len(box) != 4 or not np.isfinite(box).all():
        raise ValueError('Invalid box')
    x1,y1,x2,y2 = map(int, box)
    if not (0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]):
        raise ValueError('Box outside image')
    return x1,y1,x2,y2

def original_samples(roots, sample):
    samples = {}
    for root, view in zip(roots, [sample, *sample.get('views', [])]):
        metadata = {key: value for key, value in dict(sample, **view).items() if key != 'views'}
        metadata['id'] = view.get('source_image_id', view['id'])
        samples[root] = metadata
    return samples

class ToolExecutor:
    def __init__(self, episode, config, roots, sample, detector=None, programs=None):
        self.episode, self.config, self.roots, self.sample = episode, config, roots, sample
        self.detector = detector
        self.online_session = None
        self.runtime_state = episode.state()
        from harnessad.models.online_memory import enabled
        if enabled(config):
            from harnessad.inspection.online_session import OnlineSession
            self.online_session=OnlineSession(config,sample,episode,self.runtime_state['online_snapshot'])
        self.programs = {p['name']:p for p in programs or []}
        self.root_samples = original_samples(roots, sample)

    def execute(self, name, args):
        from harnessad.inspection.errors import HOST_PROGRAMMING_ERRORS,infrastructure_failure
        try:
            return self.episode.storage_value(self._execute(name,args))
        except HOST_PROGRAMMING_ERRORS as exc:
            raise infrastructure_failure(name,exc) from exc

    @budgeted
    def _execute(self, name, args):
        if name in self.programs:
            program = self.programs[name]
            validate(args,program['parameters'])
            results = []
            def substitute(value):
                if isinstance(value,dict): return {k:substitute(v) for k,v in value.items()}
                if isinstance(value,list): return [substitute(v) for v in value]
                if isinstance(value,str) and value.startswith('$'):
                    head,*fields = value[1:].split('.')
                    item = args if head=='args' else results[int(head.removeprefix('step'))]
                    for field in fields: item = item[int(field)] if isinstance(item,list) else item[field]
                    return item
                return value
            for step in program['steps']:
                results.append(self.execute(step['tool'],substitute(step['arguments'])))
            return dict(steps=results,images=[key for r in results for key in r.get('images',[])])
        if name not in TOOLS:
            raise ValueError('Unknown tool')
        if name == 'submit_inspection':
            from harnessad.inspection.submission_contract import validate_schema
            validate_schema(self, args, submission_schema(
                self.config.get('_select_heatmap', False), paper='paper_memory' in self.config))
            if 'detector_reviews' in args:
                args=dict(args,detector_reviews=[{'rejection_reason':None,**review}
                    for review in args['detector_reviews']])
            validate_final_judgment(args)
            if 'paper_memory' in self.config:
                from harnessad.models.visual_memory import confidence
                if not args['explanation'].strip():
                    raise ValueError('Explain the binary judgment and any visual evidence gaps')
                confidence(args['confidence'])
                for view in args.get('views', []):
                    confidence(view['confidence'])
        else:validate(args, TOOLS[name][1])
        ep = self.episode
        from harnessad.models.visual_categories import enabled as visual_enabled
        from harnessad.inspection.visual_category_session import TOOLS as visual_tools,execute as visual_execute
        if visual_enabled(self.config) and name in visual_tools|{'list_memory_categories','select_memory_category'}:
            return visual_execute(self.online_session,self,name,args)
        if name in ('list_memory_categories','select_memory_category'):
            if not self.online_session:raise ValueError('Online normal references are not enabled')
            if name=='list_memory_categories':return self.online_session.store.categories(self.online_session.snapshot,args.get('offset',0),query=args.get('query'))
            return self.online_session.select(self,args)
        if name=='detect' and 'image_id' not in args:
            from harnessad.inspection.detector_batch import execute as detect_all
            return detect_all(self,args)
        if name == 'detect_crop':
            image=ep.get(args['image_id'],'image')
            if image['display']!='rgb' or ep.root_id(image) not in self.roots:raise ValueError('Crop inference needs owned RGB')
            check_model_id(self.config,self.root_samples.get(ep.root_id(image),self.sample),args['model_id'])
            b=args['bbox']
            if not np.isfinite(b).all() or not 0<=b[0]<b[2]<=image['shape'][1] or not 0<=b[1]<b[3]<=image['shape'][0]:raise ValueError('Crop bbox outside image')
            canonical=[math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])]
            crop_args = dict(image_id=args['image_id'], box=canonical)
            if args.get('reason'):
                crop_args['reason'] = args['reason']
            crop=self.execute('crop', crop_args)
            value=self.execute('detect',dict(image_id=crop['images'][0],model_id=args['model_id'],reason=args.get('reason') or 'Fresh bbox crop inference'))
            from harnessad.inspection.geometry import root_box
            return dict(value,crop_id=crop['images'][0],root_bbox=root_box(canonical,image['to_root']),images=crop['images']+value['images'])
        if name == 'submit_inspection':
            for key in args['evidence_ids']:
                ep.get(key)
            if 'paper_memory' not in self.config:
                if args['judgment'] == 'normal' and args['findings']:
                    raise ValueError('Normal diagnosis cannot contain defect findings')
                for finding in args['findings']:
                    if finding['root_image_id'] not in self.roots:
                        raise ValueError('Finding references a different object')
                    box_checked(finding['box'], ep.get(finding['root_image_id'])['shape'])
            if self.online_session:
                from harnessad.inspection.decision import validate_submission
                args=dict(args,decision_receipt=validate_submission(self,args))
            elif ('paper_memory' in self.config and ('views' in args or len(self.roots) != 1
                    or args['judgment'] != 'normal' or args['findings'])):
                from harnessad.inspection.decision import validate_view_localization
                validate_view_localization(self, args)
            if self.config.get('_select_heatmap') or 'paper_memory' in self.config:
                from harnessad.inspection.heatmap_selection import validate_selection
                args=dict(args,selected_heatmaps=validate_selection(self,args))
            return dict(final=args)
        image = ep.get(args['image_id'], 'image')
        if image['display'] == 'comparison':
            raise ValueError('Composite display has no single-image geometry; select its original regions')
        if ep.root_id(image) not in self.roots:
            raise ValueError('Tool image belongs to a different object')
        rgb = ep.array(image['id'])
        if name == 'crop':
            x1,y1,x2,y2 = box_checked(args['box'], rgb.shape)
            view = ep.image(rgb[y1:y2,x1:x2], image, [[1,0,x1],[0,1,y1],[0,0,1]], image['display'])
            return dict(images=[view['id']])
        if name == 'enhance':
            value = Image.fromarray(rgb)
            if args['method'] == 'contrast': value = ImageEnhance.Contrast(value).enhance(1.7)
            elif args['method'] == 'edges': value = value.filter(ImageFilter.FIND_EDGES)
            else: value = ImageOps.autocontrast(value)
            view = ep.image(np.array(value), image, np.eye(3), 'enhancement')
            return dict(images=[view['id']])
        if name == 'measure':
            points = np.array([args['p1'],args['p2']],float)
            if not np.isfinite(points).all() or (points < 0).any() or (points[:,0] >= rgb.shape[1]).any() or (points[:,1] >= rgb.shape[0]).any():
                raise ValueError('Measurement points outside image')
            delta = points[1] - points[0]
            return dict(distance_pixels=float(np.linalg.norm(delta)), angle_degrees=math.degrees(math.atan2(delta[1],delta[0])))
        if name == 'compare':
            crops = []
            for box in (args['box_a'],args['box_b']):
                x1,y1,x2,y2 = box_checked(box,rgb.shape)
                crops.append(Image.fromarray(rgb[y1:y2,x1:x2]).resize((128,128)))
            a,b = [np.array(c.convert('L'),float) for c in crops]
            canvas = Image.new('RGB',(256,128)); canvas.paste(crops[0],(0,0)); canvas.paste(crops[1],(128,0))
            view = ep.register('image',np.array(canvas),dict(root_id=ep.root_id(image),to_root=np.eye(3).tolist(),
                               display='comparison',parent_id=image['id']))
            return dict(mean_absolute_difference=float(np.abs(a-b).mean()), images=[view['id']],
                        note='Resized comparison display; use original regions for coordinates. Neither region is assumed normal.')
        if name == 'texture':
            x1,y1,x2,y2 = box_checked(args['box'],rgb.shape)
            gray = rgb[y1:y2,x1:x2].mean(2)
            if min(gray.shape) < 4:
                raise ValueError('Texture window too small')
            detrended = gray - gray.mean()
            power = np.abs(np.fft.rfft2(detrended * np.outer(np.hanning(gray.shape[0]),np.hanning(gray.shape[1]))))**2
            power[0,0] = 0
            peak = np.unravel_index(power.argmax(),power.shape)
            return dict(std=float(gray.std()), periodicity=float(power.max()/max(power.sum(),1e-12)),
                        peak_frequency_bins=list(map(int,peak)))
        if name == 'detect':
            if image['display'] != 'rgb':
                raise ValueError('Detectors require real RGB, not derived display evidence')
            if True:
                check_model_id(self.config,self.root_samples.get(ep.root_id(image),self.sample),args['model_id'])
                from harnessad.models.detectors import DetectorRegistry
                registry = self.detector or DetectorRegistry(self.config)
                asset=self.config.get('assets',{}).get(args['model_id'],{})
                from harnessad.inspection.routing import require_family
                require_family(asset.get('family'))
                if self.online_session and visual_enabled(self.config):
                    from harnessad.inspection.visual_category_session import before_detect
                    before_detect(self.online_session,ep.root_id(image),asset.get('family'))
                attempt=dict(attempt_id=uuid.uuid4().hex,model_id=args['model_id'],image_id=image['id'],
                             family=asset.get('family'),reason=args.get('reason'),mode=asset.get('mode','online'),
                             asset_identity=digest(asset) if asset else None)
                ep.event('detector_selection',attempt)
                started=time.monotonic()
                from harnessad.models.online_memory import capture_reference_queries,lineage
                reference_queries=[]
                try:
                    with capture_reference_queries() as reference_queries:
                        result = registry.predict(args['model_id'],image['path'],self.root_samples.get(ep.root_id(image),self.sample))
                except Exception as exc:
                    ep.event('detector_observation',dict(attempt,status='error',seconds=time.monotonic()-started,
                        error=type(exc).__name__,message=str(exc)[:500],
                        **(dict(prepared_reference_queries=reference_queries,reference_queries_used=False) if reference_queries else {})))
                    raise
                reference_query=None
                if self.online_session and result.get('model_family')=='anomalydino':
                    sample=self.root_samples.get(ep.root_id(image),self.sample)
                    session=self.online_session;category=session.state.get('online_category',{})
                    matching=[q for q in reference_queries if q.get('store')==str(session.store.root) and
                        q.get('snapshot')==session.reference_snapshot and q.get('category_id')==category.get('id') and
                        q.get('exclude')==sorted(set(lineage(sample))) and q.get('pool')=='all']
                    if matching:
                        if False:
                            from harnessad.core.common import FrozenCodeChanged
                            raise FrozenCodeChanged('One detector attempt resolved conflicting reference queries')
                        query=matching[-1]
                        execution=dict(attempt_id=attempt['attempt_id'],requested_model_id=args['model_id'],
                            model_id=args['model_id'],resolved_model_id=result.get('model_id',args['model_id']),asset_identity=result.get('asset_identity'),
                            root_image_id=ep.root_id(image),image_id=image['id'],
                            input_scope='full_image' if image['id'] in self.roots else 'crop')
                        if result.get('schema_source_model_id') is not None:execution['schema_source_model_id']=result['schema_source_model_id']
                        body=dict({k:v for k,v in query.items() if k!='identity'},query_identity=query['identity'],execution=execution)
                        reference_query=dict(body,identity=digest(body))
                amap,valid = result.pop('heatmap'),result.pop('valid')
                placement=dict(view_root=ep.root_id(image),model_id=args['model_id'],call_id=attempt['attempt_id'])
                raw = ep.register('heatmap',amap,dict(root_id=ep.root_id(image),to_root=image['to_root'],
                    model_id=args['model_id'],source_image_id=image['id'],
                    input_scope='full_image' if image['id'] in self.roots else 'crop',provenance=result),placement=placement)
                valid_record = ep.register('valid',valid.astype(bool),dict(root_id=ep.root_id(image),
                    to_root=image['to_root'],heatmap_id=raw['id'],model_id=args['model_id']),placement=placement)
                lo,hi = float(amap[valid].min()) if valid.any() else 0.,float(amap[valid].max()) if valid.any() else 0.
                display = np.clip((amap-lo)/max(hi-lo,1e-12),0,1)
                colors = np.stack([display,np.zeros_like(display),1-display],axis=2)*255
                overlay = (rgb*.55+colors*.45).astype('uint8')
                view = ep.image(overlay,image,np.eye(3),'heatmap_overlay',placement=placement)
                from harnessad.inspection.decision import score_context
                from harnessad.inspection.trace_summary import episode_event_ref
                scope='full_image' if image['id'] in self.roots else 'crop'
                category=(self.runtime_state or {}).get('online_category',{})
                model_id = result.get('model_id', args['model_id'])
                decision=score_context(self.config,model_id,result['image_score'],scope,category.get('id'))
                if decision['family'] != result['model_family'] or not result.get('asset_identity'):
                    from harnessad.core.common import FrozenCodeChanged
                    raise FrozenCodeChanged('Detector score lacks its actual registered asset identity')
                root_id = ep.root_id(image)
                root_sample = self.root_samples.get(root_id, self.sample)
                root_shape = ep.get(root_id, 'image')['shape'][:2]
                reference_snapshot = (self.online_session.reference_snapshot if self.online_session and
                    result['model_family']=='anomalydino' else None)
                task_snapshot = self.online_session.snapshot if self.online_session else None
                score_fact = dict(decision, requested_model_id=args['model_id'], model_id=model_id,
                    execution_asset_identity=result['asset_identity'], attempt_id=attempt['attempt_id'],
                    root_image_id=root_id, image_id=image['id'], heatmap_id=raw['id'], valid_id=valid_record['id'],
                    overlay_id=view['id'], geometry=dict(shape=image['shape'][:2], root_shape=root_shape,
                        to_root=image['to_root'], source_image_sha256=image['sha256'],
                        source_root_pixel_sha256=root_sample.get('pixel_sha256')),
                    reference_snapshot=reference_snapshot, task_snapshot=task_snapshot)
                event_value = dict(attempt,status='ok',seconds=time.monotonic()-started,
                    family=result['model_family'],asset_identity=result['asset_identity'],
                    image_score=result['image_score'],minimum=lo,maximum=hi,
                    root_image_id=root_id,input_scope=scope,memory_snapshot=reference_snapshot or task_snapshot,
                    task_memory_snapshot=task_snapshot,score_fact=score_fact,
                    heatmap_id=raw['id'],valid_id=valid_record['id'],overlay_id=view['id'],calibrated_probability=None,
                    **(dict(reference_query=reference_query) if reference_query is not None else {}))
                sequence=ep.event('detector_observation',event_value)
                model_decision = {key:decision[key] for key in ('score','threshold','classification',
                    'input_scope','calibrated_probability','decision_identity')}
                observation=dict(root_image_id=root_id,image_id=image['id'],model_id=args['model_id'],
                    attempt_id=attempt['attempt_id'],requested_model_id=args['model_id'],asset_identity=result.get('asset_identity'),
                    family=result['model_family'],heatmap_id=raw['id'],valid_id=valid_record['id'],overlay_id=view['id'],
                    image_score=result['image_score'],input_scope=scope,decision=model_decision)
                if self.online_session:
                    observation['memory_snapshot']=(self.online_session.reference_snapshot if result['model_family']=='anomalydino'
                        else self.online_session.snapshot)
                    observation['task_memory_snapshot']=self.online_session.snapshot
                    if reference_query is not None:observation['reference_query']=reference_query
                if self.online_session:
                    observation['score_fact']=dict(score_fact,source_ref=episode_event_ref(
                        self.sample['id'],digest(read_json(ep.folder/'identity.json')),
                        dict(seq=sequence,kind='detector_observation',value=event_value)))
                    rows=self.runtime_state.setdefault('online_observations',[])
                    if not any(o['heatmap_id']==raw['id'] for o in rows):rows.append(observation)
                    ep.checkpoint(self.runtime_state)
                return dict(result,**{k:v for k,v in observation.items() if k not in result and k not in
                            ('reference_query','attempt_id','requested_model_id','score_fact')},minimum=lo,maximum=hi,
                            mean=float(amap[valid].mean()) if valid.any() else None,
                            images=[view['id']],display_normalization='per-image, display only')
        raise ValueError('Tool not implemented')
