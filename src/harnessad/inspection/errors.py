from contextlib import contextmanager
from contextvars import ContextVar
import threading

HOST_PROGRAMMING_ERRORS = (AttributeError, ImportError, TypeError)
_FAILURE_BOUNDARY = ContextVar('detection_failure_boundary', default=None)

class DetectorInfrastructureError(RuntimeError):
    def __init__(self, operation, error_type, message):
        self.operation, self.error_type = operation, error_type
        self.error_message = str(message)[:1000]
        super().__init__(f'Host detection failure in {operation}: {error_type}: {self.error_message}')

class DetectionDispatchBlocked(DetectorInfrastructureError):
    pass

class DetectionFailureLatch:
    def __init__(self):
        self.lock = threading.Lock()
        self.failure = None

    def fail(self, error):
        with self.lock:
            if self.failure is None:
                self.failure = error

    def check(self):
        with self.lock:
            error = self.failure
        if error is not None:
            raise DetectorInfrastructureError(error.operation, error.error_type, error.error_message) from error

def infrastructure_failure(operation, error):
    failure = DetectorInfrastructureError(operation, type(error).__name__, str(error))
    boundary = _FAILURE_BOUNDARY.get()
    if boundary is not None:
        boundary.fail(failure)
    return failure

def check_execution_health():
    boundary = _FAILURE_BOUNDARY.get()
    if boundary is not None:
        boundary.check()

def check_dispatch_health():
    try:
        check_execution_health()
    except DetectorInfrastructureError as error:
        raise DetectionDispatchBlocked(error.operation,error.error_type,error.error_message) from error

@contextmanager
def detection_failure_boundary(boundary):
    token = _FAILURE_BOUNDARY.set(boundary)
    try:
        boundary.check()
        yield
    except DetectorInfrastructureError as error:
        boundary.fail(error)
        raise
    except HOST_PROGRAMMING_ERRORS as error:
        raise infrastructure_failure('detection_runtime', error) from error
    finally:
        _FAILURE_BOUNDARY.reset(token)
