import os
import stat
import subprocess
import sys

import pytest

import sparkforge_harness.gpu as gpu
from sparkforge_harness.gpu import GpuBusy, GpuProcess, GpuQueryError, Watch, parse_compute_apps, wait_idle



def test_the_gb10_listing_parses_with_container_processes_by_host_pid():
    # spark-5, 2026-12-03, with the vllm_qwen38_next lane up: the engine core runs in a container.
    assert parse_compute_apps("2949591, VLLM::EngineCore, 93808 MiB\n") == [
        GpuProcess(2949591, "VLLM::EngineCore", 93808)]
    assert parse_compute_apps("12, python3, [N/A]\n\n") == [GpuProcess(12, "python3", None)]
    assert parse_compute_apps("7, a, b, c, 5 MiB") == [GpuProcess(7, "a, b, c", 5)]
    with pytest.raises(GpuQueryError):
        parse_compute_apps("x, y, 1 MiB")


def fake_smi(tmp_path, monkeypatch, out: str, rc: int = 0):
    exe = tmp_path / "bin" / "nvidia-smi"
    exe.parent.mkdir()
    exe.write_text(f"#!/bin/sh\nprintf '%s' '{out}'\nexit {rc}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")


# conftest stubs gpu.compute_processes for every test; this module is imported before any fixture
# runs, so this is the real function.
REAL = gpu.compute_processes


def real_compute_processes():
    return REAL


def test_the_listing_comes_from_nvidia_smi(tmp_path, monkeypatch):
    fake_smi(tmp_path, monkeypatch, "41, VLLM::EngineCore, 100 MiB\n")
    assert real_compute_processes()() == [GpuProcess(41, "VLLM::EngineCore", 100)]


def test_a_failed_listing_is_an_error_not_an_idle_gpu(tmp_path, monkeypatch):
    fake_smi(tmp_path, monkeypatch, "", rc=9)
    with pytest.raises(GpuQueryError, match="exit 9"):
        real_compute_processes()()


def test_a_listing_that_isnt_text_is_an_error_not_an_idle_gpu(tmp_path, monkeypatch):
    fake_smi(tmp_path, monkeypatch, "")
    (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/sh\nprintf '\\377\\376 bad\\n'\n")
    with pytest.raises(GpuQueryError, match="couldn't list"):
        real_compute_processes()()


def test_without_nvidia_smi_idleness_cant_be_shown(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GpuQueryError, match="isn't on PATH"):
        real_compute_processes()()
    with pytest.raises(GpuQueryError):  # so a wait for an idle GPU never succeeds without it
        gpu.wait_idle(set(), timeout_s=0, query=real_compute_processes())


def test_waiting_for_an_idle_gpu_names_the_holder_and_leaves_it_running():
    lane = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        now = [0.0]
        q = lambda: [GpuProcess(lane.pid, "VLLM::EngineCore", 93808), GpuProcess(os.getpid(), "python", 10)]
        with pytest.raises(GpuBusy, match=f"pid {lane.pid} \\(VLLM::EngineCore, 93808 MiB\\)") as e:
            wait_idle({os.getpid()}, timeout_s=10, poll_s=5, query=q, clock=lambda: now[0],
                      sleep=lambda s: now.__setitem__(0, now[0] + s))
        assert [p.pid for p in e.value.procs] == [lane.pid] and lane.poll() is None
    finally:
        lane.kill()
        lane.wait()


def test_wait_idle_returns_once_the_other_process_has_gone():
    seen = iter([[GpuProcess(5, "x", 1)], [GpuProcess(5, "x", 1)], []])
    wait_idle(set(), timeout_s=60, poll_s=1, query=lambda: next(seen), clock=lambda: 0.0, sleep=lambda s: None)


def test_the_watch_records_a_process_that_arrives_mid_measurement():
    state = {"procs": []}
    with Watch({1}, poll_s=0.01, query=lambda: list(state["procs"])) as w:
        state["procs"] = [GpuProcess(1, "mine", 1), GpuProcess(99, "lane", 2)]
        import time
        time.sleep(0.05)
        state["procs"] = []
    assert not w.clean and list(w.overlap) == [99] and "pid 99 (lane, 2 MiB)" in w.why()
    with Watch({1}, poll_s=0.01, query=lambda: [GpuProcess(1, "mine", 1)]) as w:
        pass
    assert w.clean


def test_a_listing_that_fails_mid_measurement_spoils_it():
    def broken():
        raise GpuQueryError("nvidia-smi timed out")
    with Watch(set(), poll_s=0.01, query=broken) as w:
        pass
    assert not w.clean and "timed out" in w.why()


def test_any_failed_sample_spoils_the_measurement():
    # The entry and exit looks succeed; one periodic sample in between fails with something other than
    # GpuQueryError. The polling thread records it instead of dying quietly.
    import threading
    looks, sampled = [], threading.Event()

    def listing():
        looks.append(1)
        if len(looks) == 2:
            sampled.set()
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        return []
    with Watch(set(), poll_s=0.01, query=listing) as w:
        assert sampled.wait(5)
    assert not w.clean and "UnicodeDecodeError" in w.why()


def test_a_watch_takes_one_last_look_when_the_measurement_ends():
    # A process that arrives after the last periodic poll still counts: the watch looks once more on exit.
    procs = []
    with gpu.Watch({1}, poll_s=3600, query=lambda: list(procs)) as w:
        procs.append(gpu.GpuProcess(7, "late", 10))
    assert not w.clean and 7 in w.overlap and "pid 7 (late" in w.why()
