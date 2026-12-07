from contextlib import contextmanager
import os
from pathlib import Path
from subprocess import Popen, STDOUT, TimeoutExpired
from threading import Thread
import time

_PARENT_PIPE = 'HARNESSAD_CONTROLLER_PIPE'

def _worker_pipe(env):
    reader, writer = os.pipe()
    child_env = dict(env, HARNESSAD_MANAGED_EXPERIMENT='1', **{_PARENT_PIPE: str(reader)})
    return reader, writer, dict(env=child_env, pass_fds=(reader,))

@contextmanager
def worker_options(env, managed=False):
    if not managed:
        yield {'env': env}
        return
    reader, writer, options = _worker_pipe(env)
    try:
        yield options
    finally:
        os.close(reader)
        os.close(writer)

def launch_worker(command, *, cwd, env, log, managed=False):
    options = {'env': env}
    if managed:
        reader, writer, options = _worker_pipe(env)
    try:
        process = Popen(command, cwd=cwd, stdout=log, stderr=STDOUT, start_new_session=True, **options)
    except BaseException:
        if managed:
            os.close(writer)
        raise
    finally:
        if managed:
            os.close(reader)
    if managed:
        process._controller_pipe = writer
    return process

def release_controller_pipe(process):
    writer = getattr(process, '_controller_pipe', None)
    if type(writer) is int:
        os.close(writer)
        process._controller_pipe = None

def watch_controller():
    reader = os.environ.pop(_PARENT_PIPE, None)
    if reader is None:
        return

    def wait_for_close():
        os.read(int(reader), 1)
        os._exit(0)

    Thread(target=wait_for_close, name='controller-pipe', daemon=True).start()

def _process_state(spec):
    folder = Path('/proc') / str(spec['pid'])
    try:
        state = (folder/'stat').read_text().split(') ', 1)[1].split()[0]
        if state == 'Z': return 'exited'
        command = [v.decode() for v in (folder/'cmdline').read_bytes().split(b'\0') if v]
    except (FileNotFoundError, ProcessLookupError): return 'exited'
    if not command: return 'identity_unavailable'
    return 'owned_running' if command == spec.get('command') else 'ownership_changed'

def cleanup_owned(specs, stop, *, timeout=10.):
    rows = []
    for spec in specs:
        row = dict(pid=spec['pid'], signal_sent=False)
        try:
            row['status'] = _process_state(spec)
            if row['status'] == 'owned_running':
                stop([spec]); row['signal_sent'] = True
        except Exception as exc:
            row.update(status='cleanup_error', error_type=type(exc).__name__)
        rows.append(row)
    deadline = time.monotonic() + timeout
    while True:
        pending = False
        for spec, row in zip(specs, rows):
            if row['status'] in ('exited', 'ownership_changed', 'cleanup_error'): continue
            try: row['status'] = _process_state(spec)
            except Exception as exc: row.update(status='cleanup_error', error_type=type(exc).__name__)
            pending = pending or row['status'] in ('owned_running','identity_unavailable')
        if not pending or time.monotonic() >= deadline: break
        time.sleep(min(.1, max(0., deadline-time.monotonic())))
    return dict(requested=True, completed=all(row['status'] == 'exited' for row in rows),
        pids=[row['pid'] for row in rows], services=rows, unrelated_services_affected=False)

def cleanup_managed(specs):
    rows = []
    for spec in reversed(specs):
        process = spec['_process']
        release_controller_pipe(process)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except TimeoutExpired:
                process.kill()
                process.wait()
        Path(spec['socket']).unlink(missing_ok=True)
        rows.append(dict(pid=process.pid, status='exited', returncode=process.returncode))
    return dict(requested=True, completed=True, services=rows)

