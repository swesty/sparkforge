import pytest

import sparkforge_harness.gpu as gpu
import sparkforge_harness.oracle as oracle


@pytest.fixture(autouse=True)
def idle_gpu(monkeypatch):
    """The GPU looks idle unless a test says otherwise, so the suite behaves the same on a host
    whose GPU a serving lane holds (spark-5) as on one with no GPU. test_gpu.py covers the real
    nvidia-smi listing with a stand-in nvidia-smi."""
    state = {"procs": []}
    monkeypatch.setattr(gpu, "compute_processes", lambda: list(state["procs"]))
    # The tiny test models run on the CPU; the oracle's GPU checks run anyway, against the listing
    # above (test_oracle covers the CPU path that skips them).
    monkeypatch.setattr(oracle, "_uses_gpu", lambda torch, device: True)
    return state
