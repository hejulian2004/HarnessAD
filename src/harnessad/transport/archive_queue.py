from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import lru_cache
import json
from pathlib import Path

@lru_cache(maxsize=1)
def settings():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/transport.json').read_text())

@lru_cache(maxsize=1)
def queues():
    config=settings()
    return {stage:ThreadPoolExecutor(max_workers=config[stage+'_workers'],
        thread_name_prefix='api-'+stage) for stage in ('prepare','archive')}

def submit(stage,function,*args,**kwargs):
    context=copy_context()
    return queues()[stage].submit(context.run,function,*args,**kwargs)
