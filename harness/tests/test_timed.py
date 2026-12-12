import hashlib
import json
import os
from pathlib import Path

import pytest

from sparkforge_harness import timed
from sparkforge_harness.provenance import IdentityError, checkpoint_identity


class Tok:
    """Numeric words become their ids, after a BOS of 1."""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1] + [int(w) for w in text.split()]}


def texts(n, length=40):
    """`n` texts whose token ids differ from the first word on."""
    return [" ".join(str(1000 * (i + 1) + j) for j in range(length)) for i in range(n)]


def doc(seqs, steps, identity="a" * 64):
    return {"format": timed.FORMAT, "checkpoint_identity": identity, "steps": steps, "source": "held_out_text",
            "why_source": "test", "sequences": seqs}


def test_a_plan_cuts_one_sequence_per_context_and_repeat_in_file_order():
    plan = timed.plan(Tok(), texts(4), [8, 12], 2, 3, [])
    assert [(q["ctx"], q["rep"]) for q in plan] == [(8, 1), (8, 2), (12, 1), (12, 2)]
    assert plan[1]["prefix"] == [1] + list(range(2000, 2007)) and plan[1]["own"] == [2007, 2008, 2009, 2010]
    with pytest.raises(timed.TimedError, match="need 4 timed texts"):
        timed.plan(Tok(), texts(3), [8, 12], 2, 3, [])
    with pytest.raises(timed.TimedError, match="timed text 0 has 6 tokens"):
        timed.plan(Tok(), texts(2, length=5), [8], 2, 3, [])


def test_prefixes_sharing_a_cache_block_are_refused():
    same = " ".join(str(j) for j in range(5, 20))  # with the BOS, the same first 16 tokens
    tail = lambda k: " ".join(str(k * 100 + j) for j in range(20))  # noqa: E731
    with pytest.raises(timed.TimedError, match="share their first 16"):
        timed.plan(Tok(), [same + " " + tail(7), same + " " + tail(8)], [20], 2, 3, [])
    with pytest.raises(timed.TimedError, match="fixed prompt or warm-up request 0"):
        timed.plan(Tok(), [same + " " + tail(7)], [20], 1, 3, [[1] + list(range(5, 20))])
    timed.plan(Tok(), [" ".join(["5"] * 14) + " " + tail(7), " ".join(["5"] * 14) + " " + tail(8)], [20], 2, 3, [])


def test_identical_short_prefixes_are_refused_and_distinct_ones_pass():
    # Texts whose first token is the same BOS give the same one-token prefix at context 1.
    with pytest.raises(timed.TimedError, match="are the same 1 token"):
        timed.plan(Tok(), texts(3), [1], 3, 3, [])
    timed.check_distinct([("a", [1, 2]), ("b", [1, 3]), ("c", [2])], [[1, 2, 3]])


def test_a_timed_json_is_validated_field_by_field():
    s = timed.sequence(4, 1, [1, 2, 3, 4], [5, 6, 7])
    assert s == {"ctx": 4, "rep": 1, "prefix": [1, 2, 3, 4], "positions": [4, 5], "consumed": [5, 6], "last": 7,
                 "timing": None}
    assert timed.validate(doc([s], 2), "a" * 64)
    with pytest.raises(timed.TimedError, match="not this checkpoint"):
        timed.validate(doc([s], 2), "b" * 64)
    for bad, match in (({**s, "consumed": [5]}, "consume 2"), ({**s, "positions": [4, 6]}, "positions"),
                       ({**s, "prefix": [1, 2, 3]}, "prefix must be 4"), ({**s, "last": -1}, "last produced"),
                       ({**s, "consumed": [5, True]}, "consume 2")):
        with pytest.raises(timed.TimedError, match=match):
            timed.validate(doc([bad], 2))
    with pytest.raises(timed.TimedError, match="appears twice"):
        timed.validate(doc([s, {**s, "prefix": [9, 9, 9, 9]}], 2))


def sealed(tmp_path: Path, summary: bool = True) -> Path:
    judge = timed.create_dir(tmp_path / "judge", 0o700)
    (judge / "timed.json").write_text(json.dumps(doc([timed.sequence(4, 1, [1, 2, 3, 4], [5, 6, 7])], 2)))
    (judge / "logs").mkdir()
    (judge / "logs" / "attempt1.log").write_text("log\n")
    s = None
    if summary:
        s = tmp_path / "bar" / "speedbar.json"
        s.parent.mkdir()
        s.write_text("{}")
    timed.seal(judge, run="r1", kind="none", summary=s)
    return judge


def test_create_dir_refuses_any_existing_path_and_leaves_it_alone(tmp_path):
    d = timed.create_dir(tmp_path / "new", 0o700)
    assert oct(d.stat().st_mode & 0o777) == "0o700"
    (d / "theirs.txt").write_text("kept")
    with pytest.raises(timed.TimedError, match="already exists"):
        timed.create_dir(d, 0o700)
    assert (d / "theirs.txt").read_text() == "kept"
    (tmp_path / "file").write_text("x")
    with pytest.raises(timed.TimedError, match="already exists"):
        timed.create_dir(tmp_path / "file", 0o700)


def test_seal_hashes_every_file_and_read_returns_the_tokens(tmp_path):
    judge = sealed(tmp_path)
    m = json.loads((judge / "manifest.json").read_text())
    assert m["format"] == timed.JUDGE_FORMAT and m["run"] == "r1" and m["kind"] == "none"
    assert set(m["files"]) == {"timed.json", "logs/attempt1.log"}
    assert m["files"]["logs/attempt1.log"] == hashlib.sha256(b"log\n").hexdigest()
    assert m["summary"] == {"path": str((tmp_path / "bar" / "speedbar.json").resolve()),
                            "sha256": hashlib.sha256(b"{}").hexdigest()}
    raw, got, manifest = timed.read(judge, "a" * 64)
    assert raw == (judge / "timed.json").read_bytes() and got["steps"] == 2 and manifest == m
    assert oct((judge / "manifest.json").stat().st_mode & 0o777) == "0o600"
    assert not list(judge.glob(".manifest.json.tmp"))


def test_seal_refuses_a_link_in_the_directory(tmp_path):
    judge = timed.create_dir(tmp_path / "judge", 0o700)
    (tmp_path / "elsewhere").write_text("x")
    os.symlink(tmp_path / "elsewhere", judge / "link")
    with pytest.raises(timed.TimedError, match="isn't a regular file or directory"):
        timed.seal(judge, run="r", kind="none", summary=None)
    assert not (judge / "manifest.json").exists()


def test_read_refuses_a_listed_file_that_is_missing_or_a_link(tmp_path):
    judge = sealed(tmp_path, summary=False)
    target = judge / "logs" / "attempt1.log"
    data = target.read_bytes()
    target.unlink()
    with pytest.raises(timed.TimedError, match="can't be read"):
        timed.read(judge)
    (tmp_path / "copy").write_bytes(data)
    os.symlink(tmp_path / "copy", target)  # same bytes, but through a link
    with pytest.raises(timed.TimedError, match="can't be read"):
        timed.read(judge)


def test_read_refuses_a_manifest_of_another_format(tmp_path):
    judge = sealed(tmp_path, summary=False)
    m = json.loads((judge / "manifest.json").read_text())
    for bad in ({**m, "format": "other"}, {**m, "files": {"timed.json": "short"}}, [m]):
        (judge / "manifest.json").write_text(json.dumps(bad))
        with pytest.raises(timed.TimedError, match="isn't a sparkforge-speedbar-judge/1 manifest"):
            timed.read(judge)


def test_a_hugging_face_cache_snapshot_has_an_identity(tmp_path):
    # snapshots/<rev>/ holds each shard as a symlink into ../../blobs/; the index names the shard as
    # written, so the link is followed for its bytes and accepted.
    repo = tmp_path / "models--org--m"
    blobs, snap = repo / "blobs", repo / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (blobs / "f00d").write_bytes(b"weights")
    os.symlink("../../blobs/f00d", snap / "model-00001-of-00001.safetensors")
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}))
    ident = checkpoint_identity(snap)
    assert ident["sha256"] and checkpoint_identity(snap) == ident
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "../../blobs/f00d"}}))
    with pytest.raises(IdentityError, match="outside the checkpoint"):
        checkpoint_identity(snap)


def test_seal_names_the_kept_profile_and_read_refuses_another(tmp_path):
    judge = timed.create_dir(tmp_path / "judge", 0o700)
    (judge / "timed.json").write_text(json.dumps(doc([timed.sequence(4, 1, [1, 2, 3, 4], [5, 6, 7])], 2)))
    profile = tmp_path / "vllm-decode.nsys-rep"
    profile.write_bytes(b"report")
    m = timed.seal(judge, run="r1", kind="vllm", summary=None, profile=profile)
    assert m["profile"] == {"path": str(profile.resolve()), "sha256": hashlib.sha256(b"report").hexdigest()}
    assert timed.read(judge)[2] == m
    profile.write_bytes(b"another run's")
    with pytest.raises(timed.TimedError, match="isn't the one this run kept"):
        timed.read(judge)
    profile.unlink()
    with pytest.raises(timed.TimedError, match="can't be read"):
        timed.read(judge)
    profile.symlink_to(judge / "timed.json")
    with pytest.raises(timed.TimedError, match="can't be read"):
        timed.read(judge)
