"""The GPU-idle check and watch (spec `model-onboarding`, "The oracle measures with the GPU otherwise
idle"). Standard library only, so the speed bar can use it too.

A process "uses the GPU" when `nvidia-smi --query-compute-apps` lists it: a CUDA context holds
memory on the device. That is what a serving lane looks like even while it handles no traffic, and
on the DGX Spark (GB10) the listing includes processes inside containers, by their host PID.
Graphics clients (Xorg, a desktop shell) aren't compute apps and don't count.

The harness never stops or signals another process. Before a measurement it waits for the GPU to
be free of every process it didn't start (`wait_idle`), giving up after a timeout and naming them;
during a measurement a `Watch` polls the same listing and records any newcomer, so the caller can
discard the measurement and retry. The watch polls every 5 s by default, with one more look at the
end: what it looks for is a process holding a CUDA context, such as a serving lane, which lives far
longer than that, while each nvidia-smi call costs the measured engine a little (on spark-5,
2026-12-03, polling every 0.5 s slowed vLLM's Flash Next decode by 0.4-0.7%). A process that starts
and exits between two polls isn't seen, so this is sampled idleness, not interval-level evidence,
and a caller that reports a measurement should say so.

Without a working nvidia-smi, idleness can't be shown, so the listing raises `GpuQueryError` rather
than reporting an idle GPU. A caller that runs on the CPU (the oracle on a host without CUDA) doesn't
check the GPU at all and uses `Unwatched` in place of a watch.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    name: str
    used_mib: int | None

    def describe(self) -> str:
        mem = f", {self.used_mib} MiB" if self.used_mib is not None else ""
        return f"pid {self.pid} ({self.name}{mem})"


class GpuBusy(Exception):
    """Another process kept the GPU busy past the timeout. The harness leaves it running."""

    def __init__(self, procs: list[GpuProcess], waited_s: float):
        self.procs = procs
        super().__init__(f"the GPU isn't idle: {', '.join(p.describe() for p in procs)} used it for all of the "
                         f"{waited_s:.0f} s waited; the harness never stops another process, so free the GPU and rerun")


class GpuQueryError(Exception):
    """nvidia-smi is present but its process listing failed, so idleness can't be shown."""


def parse_compute_apps(text: str) -> list[GpuProcess]:
    """Rows of `--query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`, such
    as `2949591, VLLM::EngineCore, 93808 MiB`. A memory field nvidia-smi can't fill reads `[N/A]`."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.count(",") < 2:
            raise GpuQueryError(f"nvidia-smi gave a process row without three fields: {line!r}")
        pid_s, rest = line.split(",", 1)
        name, mem_s = (x.strip() for x in rest.rsplit(",", 1))  # a name may itself hold commas
        pid_s = pid_s.strip()
        try:
            pid = int(pid_s)
        except ValueError as e:
            raise GpuQueryError(f"nvidia-smi gave a process row whose pid isn't a number: {line!r}") from e
        mem = mem_s.split()[0] if mem_s else ""
        out.append(GpuProcess(pid, name, int(mem) if mem.isdigit() else None))
    return out


def compute_processes() -> list[GpuProcess]:
    """Every process using the GPU now. Raises `GpuQueryError` when nvidia-smi is missing or fails:
    an unavailable listing is never taken for an idle GPU."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise GpuQueryError("nvidia-smi isn't on PATH, so other GPU processes can't be seen; a GPU measurement "
                            "needs it")
    try:
        r = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError) as e:  # ValueError: output that isn't text
        raise GpuQueryError(f"nvidia-smi couldn't list GPU processes: {e}") from e
    if r.returncode != 0:
        raise GpuQueryError(f"nvidia-smi couldn't list GPU processes (exit {r.returncode}): {r.stderr.strip()[:200]}")
    return parse_compute_apps(r.stdout)


def foreign(allowed: set[int], query=None) -> list[GpuProcess]:
    """The GPU processes whose pid isn't in `allowed`."""
    return [p for p in (query or compute_processes)() if p.pid not in allowed]


def wait_idle(allowed: set[int] = frozenset(), *, timeout_s: float = 600, poll_s: float = 5, query=None,
              clock=time.monotonic, sleep=time.sleep, say=None) -> None:
    """Returns once no process outside `allowed` uses the GPU; raises `GpuBusy` naming them after
    `timeout_s`. Never touches the other processes."""
    start = clock()
    told = False
    while True:
        others = foreign(set(allowed), query)
        if not others:
            return
        waited = clock() - start
        if waited >= timeout_s:
            raise GpuBusy(others, waited)
        if say and not told:
            say(f"waiting up to {timeout_s:.0f} s for the GPU to be idle: "
                + ", ".join(p.describe() for p in others) + " is using it (left running)")
            told = True
        sleep(poll_s)


class Watch:
    """Polls the GPU process listing on a thread while a measurement runs. `overlap` holds every
    process outside `allowed` seen during it; a failed listing counts too, since idleness then
    can't be shown. Use as a context manager around the measurement."""

    def __init__(self, allowed: set[int] = frozenset(), *, poll_s: float = 5, query=None):
        self.allowed = set(allowed)
        self.poll_s = poll_s
        self.query = query
        self.overlap: dict[int, GpuProcess] = {}
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _check(self) -> None:
        try:
            for p in foreign(self.allowed, self.query):
                self.overlap.setdefault(p.pid, p)
        except GpuQueryError as e:
            self.errors.append(str(e))
        except Exception as e:  # any failed sample spoils the measurement; the polling thread must not die quietly
            self.errors.append(f"the GPU listing failed: {type(e).__name__}: {e}")

    def _run(self) -> None:
        while not self._stop.wait(self.poll_s):
            self._check()

    def __enter__(self) -> "Watch":
        self._check()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._check()  # one last look, so a process that arrived at the very end counts

    @property
    def clean(self) -> bool:
        return not self.overlap and not self.errors

    def why(self) -> str:
        if self.overlap:
            return "another process used the GPU during the measurement: " + ", ".join(
                p.describe() for p in self.overlap.values())
        return "the GPU process listing failed during the measurement: " + "; ".join(self.errors[:2])


class Unwatched:
    """Stands in for a `Watch` around work that runs on the CPU, where GPU processes don't matter."""
    overlap: dict = {}
    errors: list = []
    clean = True

    def __enter__(self) -> "Unwatched":
        return self

    def __exit__(self, *exc) -> None:
        pass

    def why(self) -> str:
        return ""
