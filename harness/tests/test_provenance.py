import json
import os
import re

import pytest

from sparkforge_harness.provenance import IdentityError, checkpoint_identity


def fake_checkpoint(d, seed: int):
    """A directory shaped like a checkpoint: config.json and one safetensors shard whose tensor data
    depends on `seed` (same names and sizes for every seed, like two fine-tunes of one model)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    header = json.dumps({"w": {"dtype": "U8", "shape": [4096], "data_offsets": [0, 4096]}}).encode()
    data = bytes((seed * 31 + i) % 256 for i in range(4096))
    (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + data)
    return d


def test_the_identity_tells_apart_checkpoints_with_the_same_names_and_sizes(tmp_path):
    a, b = fake_checkpoint(tmp_path / "a", 1), fake_checkpoint(tmp_path / "b", 2)
    assert checkpoint_identity(a)["sha256"] != checkpoint_identity(b)["sha256"]
    assert checkpoint_identity(a)["sha256"] == checkpoint_identity(fake_checkpoint(tmp_path / "a2", 1))["sha256"]


def test_the_identity_covers_every_weight_byte(tmp_path):
    """Two shards with the same config, header, size and first and last MiB, differing in one byte
    in the middle, as a localized tensor edit would."""
    def shard_ckpt(d, middle: int):
        d.mkdir()
        (d / "config.json").write_text('{"model_type": "llama"}')
        n = 3 << 20
        header = json.dumps({"w": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
        data = bytearray(n)
        data[n // 2] = middle
        (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(data))
        return d
    a, b = shard_ckpt(tmp_path / "a", 0), shard_ckpt(tmp_path / "b", 1)
    assert checkpoint_identity(a)["sha256"] != checkpoint_identity(b)["sha256"]
    assert checkpoint_identity(a)["scheme"] == "sha256-full/2"



def test_the_identity_covers_shards_the_index_puts_in_a_subdirectory(tmp_path):
    def nested(d, byte: int):
        fake_checkpoint(d, seed=1)
        (d / "weights").mkdir()
        (d / "weights" / "model-00002-of-00002.safetensors").write_bytes(bytes([byte]) * 64)
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            "a": "model.safetensors", "b": "weights/model-00002-of-00002.safetensors"}}))
        return d
    a, b = nested(tmp_path / "a", 1), nested(tmp_path / "b", 2)  # differ only in the nested shard
    ida = checkpoint_identity(a)
    assert ida["sha256"] != checkpoint_identity(b)["sha256"]
    assert [f[0] for f in ida["files"]] == ["config.json", "model.safetensors", "model.safetensors.index.json",
                                           "weights/model-00002-of-00002.safetensors"]


def test_an_index_naming_a_shard_outside_the_checkpoint_is_refused(tmp_path):
    from sparkforge_harness.provenance import IdentityError
    d = fake_checkpoint(tmp_path / "c", seed=1)
    (tmp_path / "elsewhere.safetensors").write_bytes(b"x")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "../elsewhere.safetensors"}}))
    with pytest.raises(IdentityError, match="outside the checkpoint"):
        checkpoint_identity(d)



@pytest.mark.parametrize("name", ["tokenizer.json", "tiktoken.model", "chat_template.jinja", "generation_config.json"])
def test_the_identity_covers_the_tokenizer_and_every_other_top_level_file(tmp_path, name):
    """Two checkpoints with the same config and weights that differ only in one file beside them, as
    a tokenizer updated in place would (SHA-1179)."""
    a, b = fake_checkpoint(tmp_path / "a", 1), fake_checkpoint(tmp_path / "b", 1)
    (a / name).write_text("one")
    (b / name).write_text("two")
    ida = checkpoint_identity(a)
    assert ida["sha256"] != checkpoint_identity(b)["sha256"]
    assert name in [f[0] for f in ida["files"]]


def test_the_identity_follows_a_symlinked_tokenizer_and_leaves_out_dotfiles_and_subdirectories(tmp_path):
    """A Hugging Face snapshot holds every file as a symlink into its blobs: the identity reads
    through the link. A dotfile (.DS_Store, .gitattributes) or a directory nothing indexes beside the
    checkpoint changes nothing."""
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / "t1").write_text("one")
    (blobs / "t2").write_text("two")
    a = fake_checkpoint(tmp_path / "a", 1)
    (a / "tokenizer.json").symlink_to(blobs / "t1")
    before = checkpoint_identity(a)["sha256"]
    (a / ".DS_Store").write_bytes(b"\0")
    (a / "original").mkdir()
    (a / "original" / "consolidated.pth").write_bytes(b"x")
    assert checkpoint_identity(a)["sha256"] == before
    (a / "tokenizer.json").unlink()
    (a / "tokenizer.json").symlink_to(blobs / "t2")
    assert checkpoint_identity(a)["sha256"] != before


def test_a_checkpoint_without_a_config_is_refused(tmp_path):
    d = fake_checkpoint(tmp_path / "c", seed=1)
    (d / "config.json").unlink()
    with pytest.raises(FileNotFoundError):
        checkpoint_identity(d)


def test_a_config_json_that_is_a_directory_is_refused_and_a_symlinked_one_counts(tmp_path):
    """codex fp:29fc1f3c156b: a directory at config.json passed a bare existence check and was then
    left out of the identity."""
    d = fake_checkpoint(tmp_path / "c", seed=1)
    real = (d / "config.json").read_bytes()
    (d / "config.json").unlink()
    (d / "config.json").mkdir()
    with pytest.raises(IdentityError, match="config.json is a directory"):
        checkpoint_identity(d)
    (d / "config.json").rmdir()
    (tmp_path / "cfgdir").mkdir()
    (d / "config.json").symlink_to(tmp_path / "cfgdir")
    with pytest.raises(IdentityError, match="config.json is a directory"):
        checkpoint_identity(d)
    (d / "config.json").unlink()
    (tmp_path / "config-blob").write_bytes(real)
    (d / "config.json").symlink_to(tmp_path / "config-blob")  # a Hugging Face snapshot's layout
    ida = checkpoint_identity(d)
    assert "config.json" in [f[0] for f in ida["files"]]
    assert ida["sha256"] == checkpoint_identity(fake_checkpoint(tmp_path / "plain", seed=1))["sha256"]


def test_an_index_replaced_while_the_files_are_read_is_recorded_as_the_version_its_shards_came_from(
        tmp_path, monkeypatch):
    """codex fp:e2bea752c1f4: the shard list and the index's digest must come from the same bytes."""
    import sparkforge_harness.provenance as prov
    d = fake_checkpoint(tmp_path / "c", seed=1)
    (d / "weights").mkdir()
    (d / "weights" / "a.safetensors").write_bytes(b"a" * 64)
    (d / "weights" / "b.safetensors").write_bytes(b"b" * 64)
    first = json.dumps({"weight_map": {"t": "weights/a.safetensors"}})
    (d / "model.safetensors.index.json").write_text(first)
    expected = checkpoint_identity(d)
    listed = prov.covered_paths

    def list_then_replace(ckpt, index_bytes):
        names = listed(ckpt, index_bytes)
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"t": "weights/b.safetensors"}}))
        return names
    monkeypatch.setattr(prov, "covered_paths", list_then_replace)
    got = checkpoint_identity(d)
    assert got == expected  # the first index and its shard, not the second index beside the first's shard
    assert ["model.safetensors.index.json", len(first), prov._sha(first.encode())] in got["files"]


@pytest.mark.parametrize("when", ["before the listing", "after the listing"])
def test_a_config_removed_after_the_check_fails_the_identity(tmp_path, monkeypatch, when):
    """codex fp:c617e3a4c49a: every identity holds the digest of bytes read from config.json, even if
    config.json disappears between the up-front check and the read."""
    import sparkforge_harness.provenance as prov
    d = fake_checkpoint(tmp_path / "c", seed=1)
    listed = prov.covered_paths

    def remove_then_list(ckpt, index_bytes):
        if when == "before the listing":
            (d / "config.json").unlink()
        names = listed(ckpt, index_bytes)
        if when == "after the listing":
            (d / "config.json").unlink()
        return names
    monkeypatch.setattr(prov, "covered_paths", remove_then_list)
    with pytest.raises(FileNotFoundError, match="config.json"):
        checkpoint_identity(d)


def test_a_dot_prefixed_unindexed_shard_is_covered_and_other_dotfiles_are_not(tmp_path):
    """codex fp:c7078d4c3de1: the old `*.safetensors` glob (and the oracle's own) matches
    .model.safetensors, so its bytes must stay in the identity; .DS_Store still changes nothing."""
    a = fake_checkpoint(tmp_path / "a", seed=1)
    (a / ".model.safetensors").write_bytes(b"one")
    before = checkpoint_identity(a)
    assert ".model.safetensors" in [f[0] for f in before["files"]]
    (a / ".DS_Store").write_bytes(b"\0")
    assert checkpoint_identity(a)["sha256"] == before["sha256"]
    (a / ".model.safetensors").write_bytes(b"two")
    assert checkpoint_identity(a)["sha256"] != before["sha256"]


def _break(path, kind, tmp_path):
    """Put something other than a regular file at `path`."""
    path.unlink(missing_ok=True)
    if kind == "a broken link":
        path.symlink_to(tmp_path / "deleted-blob")
    elif kind == "a directory":
        path.mkdir()
    elif kind == "a link to a directory":
        (tmp_path / "somedir").mkdir(exist_ok=True)
        path.symlink_to(tmp_path / "somedir")
    elif kind == "a FIFO":
        os.mkfifo(path)
    elif kind == "a symlink loop":
        path.symlink_to(path)


KINDS = ["a broken link", "a directory", "a link to a directory", "a FIFO", "a symlink loop"]


def indexed_checkpoint(d):
    d = fake_checkpoint(d, seed=1)
    (d / "tokenizer.json").write_text("tok")
    (d / ".model.safetensors").write_bytes(b"dot shard")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    return d


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json", "model.safetensors",
                                  ".model.safetensors"])
def test_a_data_name_that_isnt_a_regular_file_fails_the_identity_naming_it(tmp_path, name, kind):
    """codex fp:e5f7c6c6fae6, fp:9242f20e01a0, fp:ef9f786ba99a: a name a loader reads as checkpoint
    data (config.json, the index, any *.safetensors, dot-prefixed too) is never left out. Whatever it
    is instead of a file (a cache blob deleted from under a snapshot, a directory, a FIFO), the call
    raises naming it, and a FIFO doesn't block it."""
    d = indexed_checkpoint(tmp_path / "c")
    checkpoint_identity(d)  # whole, it has an identity
    _break(d / name, kind, tmp_path)
    with pytest.raises((FileNotFoundError, IdentityError), match=re.escape(str(d / name))):
        checkpoint_identity(d)


@pytest.mark.parametrize("kind", KINDS)
def test_any_other_name_fails_the_identity_unless_it_is_a_directory(tmp_path, kind):
    d = indexed_checkpoint(tmp_path / "c")
    _break(d / "tokenizer.json", kind, tmp_path)
    if kind in ("a directory", "a link to a directory"):
        assert "tokenizer.json" not in [f[0] for f in checkpoint_identity(d)["files"]]
    else:
        with pytest.raises((FileNotFoundError, IdentityError), match="tokenizer.json"):
            checkpoint_identity(d)


def test_a_broken_index_link_is_not_the_same_as_no_index(tmp_path):
    """codex fp:9242f20e01a0: an unindexed checkpoint that gains a dangling index link fails instead
    of keeping its unindexed identity."""
    d = fake_checkpoint(tmp_path / "c", seed=1)
    checkpoint_identity(d)
    (d / "model.safetensors.index.json").symlink_to(tmp_path / "deleted-blob")
    with pytest.raises(FileNotFoundError, match="model.safetensors.index.json is missing or a broken link"):
        checkpoint_identity(d)


def test_dot_entries_of_any_kind_and_unindexed_subdirectories_change_nothing(tmp_path):
    d = fake_checkpoint(tmp_path / "c", seed=1)
    before = checkpoint_identity(d)
    (d / ".DS_Store").write_bytes(b"\0")
    os.mkfifo(d / ".fifo")
    (d / ".gone").symlink_to(tmp_path / "deleted")
    (d / "original").mkdir()
    (d / "original" / "consolidated.safetensors").write_bytes(b"x")
    assert checkpoint_identity(d) == before


def test_an_indexed_shard_with_a_dot_name_is_covered_and_one_that_is_a_directory_fails(tmp_path):
    d = fake_checkpoint(tmp_path / "c", seed=1)
    (d / ".shard.bin").write_bytes(b"1")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": ".shard.bin"}}))
    before = checkpoint_identity(d)["sha256"]
    (d / ".shard.bin").write_bytes(b"2")
    assert checkpoint_identity(d)["sha256"] != before
    (d / ".shard.bin").unlink()
    (d / ".shard.bin").mkdir()
    with pytest.raises(IdentityError, match=re.escape(".shard.bin is a directory")):
        checkpoint_identity(d)


unprivileged = pytest.mark.skipif(os.geteuid() == 0, reason="root reads past permission bits")


@pytest.fixture
def unreadable(tmp_path):
    """Make paths unreadable (directories 0o111, enterable but not listable; files 0o000), restoring
    their modes afterwards so pytest can clean up."""
    made = []

    def make(path):
        made.append(path)
        path.chmod(0o111 if path.is_dir() else 0o000)

    yield make
    for path in made:
        path.chmod(0o755)


@unprivileged
def test_an_unindexed_directory_the_harness_cant_list_changes_nothing(tmp_path, unreadable):
    """codex fp:e7f70a88cd4e: an unindexed directory is left out of the identity, so being unable to
    list it doesn't stop the identity being taken."""
    d = indexed_checkpoint(tmp_path / "c")
    before = checkpoint_identity(d)
    (d / "original").mkdir()
    (d / "original" / "consolidated.safetensors").write_bytes(b"x")
    unreadable(d / "original")
    assert checkpoint_identity(d) == before


@unprivileged
@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json", "model.safetensors"])
def test_an_unlistable_directory_at_a_data_name_still_fails_naming_it(tmp_path, unreadable, name):
    d = indexed_checkpoint(tmp_path / "c")
    _break(d / name, "a directory", tmp_path)
    unreadable(d / name)
    with pytest.raises(IdentityError, match=re.escape(f"{d / name} is a directory")):
        checkpoint_identity(d)


@unprivileged
@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json", "model.safetensors",
                                  "tokenizer.json"])
def test_an_unreadable_file_still_fails_naming_it(tmp_path, unreadable, name):
    d = indexed_checkpoint(tmp_path / "c")
    unreadable(d / name)
    with pytest.raises(IdentityError, match=re.escape(f"{d / name} can't be opened")):
        checkpoint_identity(d)
