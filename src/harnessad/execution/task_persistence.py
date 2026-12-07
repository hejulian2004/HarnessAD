from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
from typing import Callable

@dataclass(frozen=True)
class TaskWrite:
    persist: Callable[[], dict]

def run_buffered_tasks(rows, inspect, completed, window, admission_check=None):
    detecting = {}
    writing = {}
    next_index = 0
    failure = None
    with ThreadPoolExecutor(max_workers=window, thread_name_prefix='inspect') as detectors, \
            ThreadPoolExecutor(max_workers=min(2, window), thread_name_prefix='task-write') as writers:
        while True:
            while (failure is None and next_index < len(rows) and len(detecting) < window
                   and len(detecting) + len(writing) < 2 * window):
                try:
                    if admission_check is not None:
                        admission_check()
                    future = detectors.submit(copy_context().run, inspect, rows[next_index])
                except BaseException as error:
                    failure = error
                    break
                detecting[future] = next_index
                next_index += 1
            if not detecting and not writing:
                break
            done, _ = wait((*detecting, *writing), return_when=FIRST_COMPLETED)
            for future in done:
                if future in writing:
                    index = writing.pop(future)
                else:
                    index = detecting.pop(future)
                try:
                    result = future.result()
                    if isinstance(result, TaskWrite):
                        writing[writers.submit(result.persist)] = index
                    else:
                        completed(index, result)
                except BaseException as error:
                    if failure is None:
                        failure = error
    if failure is not None:
        raise failure
