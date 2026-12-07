from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np
from harnessad.core.common import digest, immutable_json, read_json, resolve, write_json, FrozenCodeChanged
from harnessad.inspection.runtime import inspect, policy_identity
from harnessad.transport.api import BudgetExceeded, FlashClient
from harnessad.core.data import public_sample

INDUS_AGENT = {'mvtec': .836, 'mpdd': .727, 'visa': .768, 'dtd': .956, 'sdd': .889}

def reference_for(row):
    reference = dict(judgment='anomalous' if row['label'] else 'normal')
    for key in ('reference_answer','reference_answers','answer','box','defect_type'):
        if key in row:
            reference[key] = row[key]
    return reference

def classification_outcome(row):
    if row.get('status') != 'complete':
        return 'technical_failure'
    prediction = row.get('prediction')
    if prediction not in ('normal', 'anomalous'):
        return 'uncertain'
    label = row.get('label')
    if type(label) is not int or label not in (0, 1):
        return 'unknown_label'
    if label:
        return 'true_positive' if prediction == 'anomalous' else 'false_negative'
    return 'true_negative' if prediction == 'normal' else 'false_positive'

def classification_counts(records):
    counts = Counter(classification_outcome(row) for row in records)
    tp, tn, fp, fn = (counts[name] for name in ('true_positive', 'true_negative', 'false_positive', 'false_negative'))
    evaluable = tp + tn + fp + fn
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, images=len(records), evaluable=evaluable,
        unavailable={name: counts[name] for name in ('technical_failure', 'uncertain', 'unknown_label')},
        accuracy=ratio(tp+tn, evaluable), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        f1=ratio(2*tp, 2*tp+fp+fn), balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None)

def metrics(records):
    grouped = defaultdict(list)
    for row in records:
        if row['label'] not in (0,1) or type(row['label']) is bool:
            raise ValueError('Offline binary label must be integer 0 or 1')
        grouped[row['source']].append(row)
    reports = {}
    for source,rows in grouped.items():
        pos = [r for r in rows if r['label']==1]
        neg = [r for r in rows if r['label']==0]
        tp = sum(r.get('prediction') == 'anomalous' for r in pos)
        tn = sum(r.get('prediction') == 'normal' for r in neg)
        fn,fp = len(pos)-tp,len(neg)-tn
        recall = tp/len(pos) if pos else None
        specificity = tn/len(neg) if neg else None
        reports[source] = dict(images=len(rows),anomalous=len(pos),normal=len(neg),tp=tp,tn=tn,fp=fp,fn=fn,
                               recall=recall,specificity=specificity,
                               balanced_accuracy=(recall+specificity)/2 if pos and neg else None,
                               f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                               incomplete=sum(r.get('status')!='complete' for r in rows),
                               uncertain=sum(r.get('prediction')=='uncertain' for r in rows))
    values = [r['balanced_accuracy'] for r in reports.values()]
    valid = bool(values) and all(v is not None for v in values)
    return dict(by_source=reports,mean_ba=float(np.mean(values)) if valid else None,
                images=len(records),coverage=sum(r.get('status')=='complete' for r in records)/len(records) if records else 0.,
                total_tokens=sum(r.get('tokens',0) for r in records),
                mean_seconds=float(np.mean([r.get('elapsed_seconds',0) for r in records])) if records else 0.)

def bootstrap(records, repetitions=1000, seed=42):
    rng = np.random.default_rng(seed)
    grouped = defaultdict(lambda:defaultdict(list))
    for row in records:
        grouped[row['source']][row['object_id']].append(row)
    values = []
    for _ in range(repetitions):
        sample = []
        for objects in grouped.values():
            keys = list(objects)
            for key in rng.choice(keys,len(keys),replace=True):
                sample.extend(objects[key])
        score = metrics(sample)['mean_ba']
        if score is not None:
            values.append(score)
    return dict(interval_95=np.quantile(values,[.025,.975]).tolist() if values else None,
                resamples=len(values),method='dataset-stratified physical-object cluster bootstrap')

def evaluate(config, manifest, output, split='development', client=None, repeat=0):
    output = Path(output).resolve()
    rows = [r for r in manifest['rows'] if r['split']==split]
    if not rows:
        raise ValueError('No evaluation rows for requested split')
    if any('label' not in r for r in rows):
        raise ValueError('Offline evaluation labels are required')
    identity = dict(manifest=manifest['identity'],config=digest(config),split=split,repeat=repeat,
                    policy=policy_identity(resolve(config['policy_dir'])))
    immutable_json(output/'identity.json',identity)
    def run_one(row):
        folder=output/'episodes'/digest(row['id'])[:24]
        public = public_sample(row)
        owned=FlashClient(config) if workers>1 and isinstance(client,FlashClient) else None
        try:
            result = inspect(config,public,folder,manifest['identity'],owned or client)
        except (BudgetExceeded,FrozenCodeChanged):
            raise
        except Exception as exc:
            result = dict(status='incomplete',final=None,error=type(exc).__name__,usage={},elapsed_seconds=0.,episode=str(folder))
        finally:
            if owned: owned.budget.db.close()
        final = result.get('final') or {}
        record=dict(id=row['id'],source=row['source'],category=row['category'],object_id=row['object_id'],
                            label=row['label'],prediction=final.get('judgment') if result['status']=='complete' else None,
                            status=result['status'],tokens=sum(result.get('usage',{}).values()),
                            elapsed_seconds=result.get('elapsed_seconds',0),episode=result.get('episode'),
                            findings=final.get('findings',[]),reference=reference_for(row))
        from harnessad.inspection.routing import episode_usage
        record['detector_usage']=episode_usage(result.get('episode') or folder)
        for key in ('canonical_category','category_aliases'):
            if key in row: record[key] = row[key]
        if row['label']==1 and has_grounding(row):
            record['box_iou'] = grounding_iou(row,final,result['status'],episode=result.get('episode') or folder)
        return record
    workers=config.get('evaluation_workers',1)
    if type(workers) is not int or not 1<=workers<=16: raise ValueError('evaluation_workers must be 1–16')
    completed={}
    def finished(index,record):
        completed[index]=record
        write_json(output/'progress.json',dict(completed=len(completed),total=len(rows),split=split,workers=workers))
    if workers==1:
        for index,row in enumerate(rows): finished(index,run_one(row))
    else:
        from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
        with ThreadPoolExecutor(max_workers=workers) as executor:
            iterator=iter(enumerate(rows));pending={}
            def submit_next():
                item=next(iterator,None)
                if item is not None:
                    index,row=item;pending[executor.submit(run_one,row)]=index
            for _ in range(min(workers,len(rows))): submit_next()
            try:
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        index=pending.pop(future);finished(index,future.result());submit_next()
            except BaseException:
                for future in pending:future.cancel()
                raise
    records=[completed[i] for i in range(len(rows))]
    from collections import Counter
    report = dict(identity=identity,records=records,metrics=metrics(records),
                  completion=dict(status='finished',planned=len(rows),processed=len(records),
                                  by_source=dict(Counter(r['source'] for r in rows))))
    from harnessad.inspection.routing import summarize_routing
    report['detector_routing']=summarize_routing(records)
    localized = [r['box_iou'] for r in records if 'box_iou' in r]
    report['grounding'] = dict(anomalies_with_annotations=len(localized),
                              box_miou=float(np.mean(localized)) if localized else None,
                              localization_at_05=float(np.mean(np.array(localized)>=.5)) if localized else None)
    if split in ('test','acceptance'):
        report['bootstrap'] = bootstrap(records)
    write_json(output/'report.json',report)
    return report

def has_grounding(row):
    return any(view.get('mask') or view.get('box') for view in [row]+row.get('views',[]))

def grounding_details(row,final,status,*,root_ids=None,episode=None):
    import json
    from harnessad.core.json_store import JsonStore
    from PIL import Image
    from harnessad.core.common import sha
    views=[row]+row.get('views',[])
    if root_ids is None and episode and (Path(episode)/'episode.json').exists():
        db=JsonStore(Path(episode)/'episode.json', readonly=True)
        try:
            saved=db.select('state', ('value',), where=lambda row: row['id']==1).fetchone()
            if saved:root_ids=json.loads(saved[0]).get('roots')
        finally:db.close()
    findings=final.get('findings',[]) if status=='complete' and final.get('judgment')=='anomalous' else []
    if root_ids is None:
        if len(views)>1 and findings:raise ValueError('Multi-view grounding requires registered original view roots')
        known={f.get('root_image_id') for f in findings}
        if len(known)>1:raise ValueError('Grounding cannot combine different unbound image roots')
        root_ids=[next(iter(known),None)]*len(views)
    if len(root_ids)!=len(views):raise ValueError('Grounding view/root binding differs from the original views')
    records=[]
    for i,(view,root) in enumerate(zip(views,root_ids)):
        record=dict(view_id=view.get('id',str(i)),root_image_id=root,iou=None,annotation_status='unannotated')
        if not view.get('box') and not view.get('mask'):records.append(record);continue
        truth=view.get('box')
        if not truth:
            if not view.get('mask_sha256'):
                raise ValueError('Grounding annotation changed or missing identity')
            with Image.open(resolve(view['mask'])) as image:yy,xx=np.nonzero(np.array(image.convert('L'))>0)
            truth=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)] if len(xx) else None
        matched=[f['box'] for f in findings if f.get('root_image_id')==root]
        score=0.
        if truth and matched:
            predicted=[min(b[0] for b in matched),min(b[1] for b in matched),max(b[2] for b in matched),max(b[3] for b in matched)]
            x1,y1=max(truth[0],predicted[0]),max(truth[1],predicted[1])
            x2,y2=min(truth[2],predicted[2]),min(truth[3],predicted[3])
            intersection=max(x2-x1,0)*max(y2-y1,0)
            area=lambda b:max(b[2]-b[0],0)*max(b[3]-b[1],0)
            score=float(intersection/max(area(truth)+area(predicted)-intersection,1e-12))
        record.update(iou=score,annotation_status='annotated' if truth else 'empty_positive_mask',predicted_boxes=len(matched))
        records.append(record)
    scores=[r['iou'] for r in records if r['iou'] is not None]
    return dict(mean_iou=float(np.mean(scores)) if scores else None,views=records,
        aggregation='equal annotated-view mean per task; missing predictions score zero; unannotated views unavailable')

def grounding_iou(row,final,status,*,root_ids=None,episode=None):
    return grounding_details(row,final,status,root_ids=root_ids,episode=episode)['mean_iou']

def release_gate(parent, candidate):
    pass
    old_ids = {r['id'] for r in parent['records']}; new_ids = {r['id'] for r in candidate['records']}
    if old_ids != new_ids or len(old_ids)!=len(parent['records']) or len(new_ids)!=len(candidate['records']):
        raise ValueError('Cannot select from different evaluation samples')
    old_truth = {r['id']:(r['source'],r['label'],r['object_id']) for r in parent['records']}
    if any(old_truth[r['id']]!=(r['source'],r['label'],r['object_id']) for r in candidate['records']):
        raise ValueError('Candidate changed evaluation truth or grouping')
    old,new = parent['metrics'],candidate['metrics']
    if new['coverage'] != 1 or old['mean_ba'] is None or new['mean_ba'] is None:
        return dict(accepted=False,reason='Incomplete coverage or unavailable BA')
    import math
    if not all(math.isfinite(v) for v in (old['mean_ba'],new['mean_ba'])):
        return dict(accepted=False,reason='Non-finite detection score')
    if new['mean_ba'] < old['mean_ba']:
        return dict(accepted=False,reason='Detection BA is below the retained best; keep the previous version')
    for source,baseline in old['by_source'].items():
        if new['by_source'][source]['balanced_accuracy'] < baseline['balanced_accuracy']-.01-1e-12:
            return dict(accepted=False,reason='Per-dataset regression exceeds one percentage point')
    improved = new['mean_ba'] > old['mean_ba']
    cheaper = new['mean_ba'] == old['mean_ba'] and new['total_tokens'] < old['total_tokens']
    return dict(accepted=bool(improved or cheaper),reason='BA gain or equal BA with fewer tokens' if improved or cheaper else 'No measured gain')

def attribution(proposal, parent, candidate):
    def correct(row):
        return row['prediction'] == ('anomalous' if row['label'] else 'normal') and row['status']=='complete'
    before = {r['id']:correct(r) for r in parent['records']}
    after = {r['id']:correct(r) for r in candidate['records']}
    fixes = {k for k in before if not before[k] and after[k]}
    regressions = {k for k in before if before[k] and not after[k]}
    def score(predicted,observed):
        predicted = set(predicted)
        return dict(predicted=sorted(predicted),observed=sorted(observed),hits=sorted(predicted & observed),
                    precision=len(predicted & observed)/len(predicted) if predicted else None,
                    recall=len(predicted & observed)/len(observed) if observed else None)
    return dict(fixes=score(proposal['predicted_fixes'],fixes),
                regressions=score(proposal['predicted_regressions'],regressions),
                note='Task deltas are observational attribution, not proof of causal effect.')

def benchmark_gate(report):
    actual = report['metrics']['by_source']
    complete = set(actual)==set(INDUS_AGENT) and report['metrics']['coverage']==1
    passed = complete and report['metrics']['mean_ba'] is not None and report['metrics']['mean_ba'] >= .85
    if complete:
        passed &= all(actual[k]['balanced_accuracy'] is not None and actual[k]['balanced_accuracy'] >= v-.01-1e-12
                      for k,v in INDUS_AGENT.items())
    return dict(passed=bool(passed),target_mean_ba=.85,reference=INDUS_AGENT,
                note='Paper-score comparison; exact protocol equivalence must be established separately.')
