import pytest

import sparkforge_harness.gpu as gpu


@pytest.fixture(autouse=True)
def idle_gpu(monkeypatch):
    """The GPU looks idle unless a test says otherwise, so the suite behaves the same on a host
    whose GPU a serving lane holds (spark-5) as on one with no GPU. test_gpu.py covers the real
    nvidia-smi listing with a stand-in nvidia-smi."""
    state = {"procs": []}
    monkeypatch.setattr(gpu, "compute_processes", lambda: list(state["procs"]))
    return state
