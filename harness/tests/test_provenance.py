import json

import pytest

from sparkforge_harness.provenance import checkpoint_identity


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
    with pytest.raises(FileNotFoundError, match="no config.json file"):
        checkpoint_identity(d)
    (d / "config.json").rmdir()
    (tmp_path / "cfgdir").mkdir()
    (d / "config.json").symlink_to(tmp_path / "cfgdir")
    with pytest.raises(FileNotFoundError, match="no config.json file"):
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


@pytest.mark.parametrize("name", ["model.safetensors", "tokenizer.json"])
def test_a_broken_symlink_is_refused_rather_than_left_out(tmp_path, name):
    """codex fp:e5f7c6c6fae6: an unindexed snapshot whose weight blob was deleted from the cache
    must not get an identity with the weights silently missing."""
    d = fake_checkpoint(tmp_path / "c", seed=1)
    blob = tmp_path / "blob"
    blob.write_bytes((d / "model.safetensors").read_bytes())
    (d / name).unlink(missing_ok=True)
    (d / name).symlink_to(blob)
    checkpoint_identity(d)  # whole, it has an identity
    blob.unlink()
    with pytest.raises(FileNotFoundError, match=f"{name} is missing or a broken link"):
        checkpoint_identity(d)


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
