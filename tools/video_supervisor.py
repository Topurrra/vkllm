"""Optional process supervisor for a single local service and its child workers."""
from __future__ import annotations

from collections import deque
import multiprocessing as mp
import os
from pathlib import Path
import signal
import tempfile
import time


def _windows_job():
    """Own the service and descendants from before the listener opens."""
    import ctypes as ct
    from ctypes import wintypes as w

    class Limits(ct.Structure):
        _fields_ = [
            ("process_time", ct.c_longlong), ("job_time", ct.c_longlong),
            ("flags", w.DWORD), ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t),
            ("count", w.DWORD), ("affinity", ct.c_size_t), ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class Extended(ct.Structure):
        _fields_ = [("limits", Limits), ("io", ct.c_ulonglong * 6),
                    ("memory", ct.c_size_t * 4)]

    api = ct.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, ct.c_int, w.LPVOID, w.DWORD]
    api.GetCurrentProcess.restype = w.HANDLE
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.CloseHandle.argtypes = [w.HANDLE]
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    info = Extended()
    info.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (api.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info))
            and api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        error = ct.get_last_error()
        api.CloseHandle(job)
        raise ct.WinError(error)
    # The non-inheritable handle stays open until the service process exits.
    return job


def _child(serve, args, pulse, directory):
    if os.name == "nt":
        _windows_job()
    else:
        os.setsid()
    pulse.value = time.monotonic()
    tempfile.tempdir = directory
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = directory
    serve(*args, pulse)


def supervise(serve, *args):
    """Restart a failed listener, never replay a request or a queued recording."""
    ctx = mp.get_context("spawn")
    failures = deque()
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while True:
            with tempfile.TemporaryDirectory(prefix="vk-service-") as directory:
                pulse = ctx.RawValue("d", time.monotonic())
                child = ctx.Process(target=_child, args=(serve, args, pulse, str(Path(directory).resolve())))
                child.start()
                stalled = False
                try:
                    while child.is_alive():
                        child.join(0.5)
                        # Driven by the accept loop, independent of rendering speed.
                        if time.monotonic() - pulse.value > 30:
                            stalled = True
                            break
                finally:
                    if child.is_alive():
                        child.terminate()
                        child.join(3)
                        if child.is_alive():
                            child.kill()
                            child.join()
                    if os.name != "nt":
                        # The listener was its own session leader. No other
                        # process group is ever targeted on startup failure.
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    code = child.exitcode
                    child.close()
                if not stalled and code == 0:
                    return
            now = time.monotonic()
            while failures and now - failures[0] > 300:
                failures.popleft()
            failures.append(now)
            if len(failures) > 3:
                raise SystemExit("listener restart limit reached, check configuration and device")
            delay = 1 << (len(failures) - 1)
            print(f"Listener failed or stopped responding. Restarting in {delay}s.", flush=True)
            time.sleep(delay)
    except KeyboardInterrupt:
        return
    finally:
        signal.signal(signal.SIGTERM, previous)
