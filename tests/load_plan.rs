//! The GPU load plan of a hybrid checkpoint, driven against host memory: which buffers exist, the
//! bytes of each, the expert repack checked against the checkpoint independently of the loader,
//! the read-back check, and PLE rows read from disk.
use anyhow::Result;
use sparkforge::config::ModelSpec;
use sparkforge::load_plan::{host_scratch_bytes, load, plan, samples, samples_with, verify, verify_samples, Device, LoadPlan, PleMode, FILL_THREADS};
use sparkforge::repack::{e4m3_to_s0e5m3, unpack_fp4};
use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};

mod common;

/// GPU memory as host vectors.
struct Host;

impl Device for Host {
    type Buf = Vec<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<Vec<u8>> {
        Ok(vec![0xee; bytes])
    }
    fn write(&mut self, buf: &mut Vec<u8>, off: usize, src: &[u8]) -> Result<()> {
        buf[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }
    fn read(&mut self, buf: &Vec<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&buf[off..off + dst.len()]);
        Ok(())
    }
}

fn tiny() -> (ModelSpec, Checkpoint) {
    let s = ModelSpec::from_json(&common::tiny_config().to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let d = common::write_hybrid("load-plan", &common::tiny_config(), &ts, &common::TINY_VOCAB_SIZES);
    let dir = resolve_checkpoint_dir(&d).unwrap();
    (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap())
}

fn buffer<'a>(p: &'a LoadPlan, name: &str) -> &'a sparkforge::load_plan::Buffer {
    p.buffers.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("no buffer {name}"))
}

fn tensor(ck: &Checkpoint, name: &str) -> Vec<u8> {
    let mut v = vec![];
    ck.read_into(&ck.tensors[name], &mut v).unwrap();
    v
}

const L0: &str = "model.language_model.layers.0.mlp.experts";

#[test]
fn experts_are_grouped_per_layer_and_every_checked_byte_is_placed() {
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    // Resident: every checked byte is copied.
    assert_eq!((p.bytes, p.on_disk_bytes), (p.check.bytes, 0));
    // 4 experts of gate|up (64 x 64 FP4) and down (64 x 32 FP4), their scales, and the scalars.
    for (name, bytes) in [("gate_up.weight", 4 * 64 * 32), ("gate_up.scale", 4 * 64 * 4), ("down.weight", 4 * 64 * 16), ("down.scale", 4 * 64 * 2),
        ("weight_scale_2", 4 * 3 * 4), ("input_scale", 4 * 3 * 4)] {
        assert_eq!(buffer(&p, &format!("layers.0.mlp.experts.{name}")).bytes, bytes, "{name}");
    }
    // The MTP experts are weight-only NVFP4: no activation scales.
    assert!(p.buffers.iter().any(|b| b.name == "mtp.layers.0.mlp.experts.weight_scale_2"));
    assert!(!p.buffers.iter().any(|b| b.name == "mtp.layers.0.mlp.experts.input_scale"));
    // No per-expert tensor keeps a buffer of its own; other tensors do, by canonical name.
    assert!(!p.buffers.iter().any(|b| b.name.contains(".mlp.experts.0.")));
    assert_eq!(buffer(&p, "layers.0.mlp.gate.weight").bytes, 4 * 64 * 2);
    // 4 layers + 1 MTP layer, 6 or 5 expert buffers each.
    assert_eq!(p.buffers.iter().filter(|b| b.name.contains(".mlp.experts.")).count(), 4 * 6 + 5);
}

#[test]
fn disk_mode_leaves_only_the_table_shards_on_disk() {
    let (s, ck) = tiny();
    let (r, d) = (plan(&ck, &s, PleMode::Resident).unwrap(), plan(&ck, &s, PleMode::Disk).unwrap());
    // 4 shards x 15 rows x (8 value bytes + 1 scale byte).
    assert_eq!(d.on_disk_bytes, 4 * 15 * 9);
    assert_eq!(d.bytes + d.on_disk_bytes, r.bytes);
    assert!(!d.buffers.iter().any(|b| b.name.contains("ngram_embedding.shard_")));
    assert_eq!(r.buffers.iter().filter(|b| b.name.contains("ngram_embedding.shard_")).count(), 8);
    // The table's global scale and the size tensors stay resident.
    for name in ["layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] {
        buffer(&d, name);
    }
}

#[test]
fn a_loaded_expert_unpacks_to_the_checkpoints_gate_and_up_rows() {
    // Checked against the checkpoint directly, not through the loader's own fill code.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let bufs = load(&mut Host, &ck, &p, 1 << 20).unwrap();
    let at = |name: &str| &bufs[p.buffers.iter().position(|b| b.name == name).unwrap()];
    let x = 2;
    let (gate, up) = (tensor(&ck, &format!("{L0}.{x}.gate_proj.weight")), tensor(&ck, &format!("{L0}.{x}.up_proj.weight")));
    let block = &at("layers.0.mlp.experts.gate_up.weight")[x * 2048..(x + 1) * 2048];
    let mut rows = vec![0u8; 2048];
    unpack_fp4(block, 64, 64, &mut rows).unwrap();
    assert_eq!(&rows[..1024], &gate[..]);
    assert_eq!(&rows[1024..], &up[..]);
    // Scales: (64/16 = 4 blocks, 64 rows) per expert; row r < 32 is gate row r, else up row r - 32.
    let (gs, us) = (tensor(&ck, &format!("{L0}.{x}.gate_proj.weight_scale")), tensor(&ck, &format!("{L0}.{x}.up_proj.weight_scale")));
    let sc = &at("layers.0.mlp.experts.gate_up.scale")[x * 256..(x + 1) * 256];
    for c in 0..4 {
        for r in 0..64 {
            let src = if r < 32 { gs[r * 4 + c] } else { us[(r - 32) * 4 + c] };
            assert_eq!(sc[c * 64 + r], e4m3_to_s0e5m3(src).unwrap(), "block {c} row {r}");
        }
    }
    // Global scales: [expert, (gate, up, down)] as stored.
    let ws2 = at("layers.0.mlp.experts.weight_scale_2");
    for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
        assert_eq!(&ws2[(x * 3 + j) * 4..][..4], &tensor(&ck, &format!("{L0}.{x}.{proj}.weight_scale_2"))[..]);
    }
    // A tensor copied as stored.
    assert_eq!(at("layers.0.mlp.gate.weight"), &tensor(&ck, "model.language_model.layers.0.mlp.gate.weight"));
}

#[test]
fn a_small_staging_buffer_copies_the_same_bytes() {
    // 4 KiB staging: the 16 KiB embedding goes in parts, the 2 KiB expert blocks one batch at a time.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    assert_eq!(load(&mut Host, &ck, &p, 4096).unwrap(), load(&mut Host, &ck, &p, 1 << 20).unwrap());
    // A packed piece larger than the staging buffer is an error, not a partial copy.
    let err = format!("{:#}", load(&mut Host, &ck, &p, 1024).unwrap_err());
    assert!(err.contains("does not fit the 1024-byte staging buffer"), "{err}");
}

#[test]
fn read_back_verifies_every_buffer_and_names_a_mismatch() {
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let mut bufs = load(&mut Host, &ck, &p, 1 << 20).unwrap();
    // Every buffer is under 64 MiB, so everything is read back.
    let v = verify(&mut Host, &ck, &p, &bufs).unwrap();
    assert_eq!((v.buffers, v.bytes), (p.buffers.len(), p.bytes));
    // One flipped byte in the last expert's down weights.
    let bi = p.buffers.iter().position(|b| b.name == "layers.3.mlp.experts.down.weight").unwrap();
    let last = bufs[bi].len() - 1;
    bufs[bi][last] ^= 0x10;
    let err = format!("{:#}", verify(&mut Host, &ck, &p, &bufs).unwrap_err());
    assert!(err.contains("layers.3.mlp.experts.down.weight piece 3 differs from the checkpoint"), "{err}");
}

#[test]
fn large_buffers_are_sampled_at_their_first_and_last_piece_and_edges() {
    // With 1 KiB thresholds: an expert buffer (8 KiB, 4 pieces) is read at experts 0 and 3, and the
    // 16 KiB embedding by its first and last KiB.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let sm = samples_with(&p, &ck, 1024, 1024);
    let of = |name: &str| {
        let bi = p.buffers.iter().position(|b| b.name == name).unwrap();
        sm.iter().filter(|x| x.0 == bi).map(|x| (x.1, x.2, x.3)).collect::<Vec<_>>()
    };
    assert_eq!(of("layers.0.mlp.experts.gate_up.weight"), vec![(0, 0, 2048), (3, 0, 2048)]);
    assert_eq!(of("embed_tokens.weight"), vec![(0, 0, 1024), (0, 15 * 1024, 1024)]);
    // A corrupted middle expert is outside these samples; the last one is caught.
    let mut bufs = load(&mut Host, &ck, &p, 1 << 20).unwrap();
    let bi = p.buffers.iter().position(|b| b.name == "layers.0.mlp.experts.gate_up.weight").unwrap();
    bufs[bi][2048 + 5] ^= 1;
    verify_samples(&mut Host, &ck, &p, &bufs, &sm).unwrap();
    bufs[bi][3 * 2048 + 5] ^= 1;
    assert!(verify_samples(&mut Host, &ck, &p, &bufs, &sm).is_err());
}

#[test]
fn ple_rows_are_gathered_from_their_shards() {
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    let t = &p.ple_table;
    assert_eq!((t.rows_per_shard, t.shards.len(), t.row_bytes.clone(), t.rows()), (15, 4, vec![8, 1], 60));
    let rows = [0u64, 14, 15, 59, 31];
    let mut out = vec![0u8; rows.len() * 9];
    t.gather(&ck, &rows, &mut out).unwrap();
    let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    for (i, &r) in rows.iter().enumerate() {
        let (shard, row) = (r as usize / 15, r as usize % 15);
        let w = tensor(&ck, &format!("{table}.shard_{shard}.weight"));
        let sc = tensor(&ck, &format!("{table}.shard_{shard}.weight_scale"));
        assert_eq!(&out[i * 8..(i + 1) * 8], &w[row * 8..(row + 1) * 8], "row {r}");
        assert_eq!(out[rows.len() * 8 + i], sc[row], "row {r} scale");
    }
    let err = format!("{:#}", t.gather(&ck, &[60], &mut [0u8; 9]).unwrap_err());
    assert!(err.contains("PLE row 60 is outside the table's 60 rows"), "{err}");
}

#[test]
fn a_negative_expert_scale_fails_the_load_naming_the_buffer() {
    // The checkpoint's E4M3 scales must be finite and not negative to become S0E5M3.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    let name = format!("{L0}.1.up_proj.weight_scale");
    let t = &ck.tensors[&name];
    let path = ck.shards[t.shard].path.clone();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[t.start as usize] = 0x80 | 0x38;
    let d = common::dir("load-plan-negative");
    std::fs::write(d.join("model.safetensors"), &bytes).unwrap();
    std::fs::copy(ck.dir.join("config.json"), d.join("config.json")).unwrap();
    let ck2 = Checkpoint::open(&d).unwrap();
    let err = format!("{:#}", load(&mut Host, &ck2, &p, 1 << 20).unwrap_err());
    assert!(err.contains("copying layers.0.mlp.experts.gate_up.scale") && err.contains("is negative"), "{err}");
}

#[test]
fn a_buffer_under_the_whole_threshold_is_read_back_whole() {
    // With a 1 MiB whole threshold and 1 KiB edges, the 16 KiB embedding is one stored tensor in a
    // small buffer: it is read whole, so a byte flipped in its middle fails verification.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let sm = samples_with(&p, &ck, 1 << 20, 1024);
    let bi = p.buffers.iter().position(|b| b.name == "embed_tokens.weight").unwrap();
    assert_eq!(sm.iter().filter(|x| x.0 == bi).map(|x| (x.1, x.2, x.3)).collect::<Vec<_>>(), vec![(0, 0, 16 * 1024)]);
    let mut bufs = load(&mut Host, &ck, &p, 1 << 20).unwrap();
    bufs[bi][8 * 1024] ^= 1;
    let err = format!("{:#}", verify_samples(&mut Host, &ck, &p, &bufs, &sm).unwrap_err());
    assert!(err.contains("embed_tokens.weight piece 0 differs from the checkpoint at byte 8192"), "{err}");
}

/// `Host`, counting the allocations and writes made through it.
#[derive(Default)]
struct Counting {
    allocs: usize,
    writes: usize,
}

impl Device for Counting {
    type Buf = Vec<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<Vec<u8>> {
        self.allocs += 1;
        Host.alloc(bytes)
    }
    fn write(&mut self, buf: &mut Vec<u8>, off: usize, src: &[u8]) -> Result<()> {
        self.writes += 1;
        Host.write(buf, off, src)
    }
    fn read(&mut self, buf: &Vec<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        Host.read(buf, off, dst)
    }
}

#[test]
fn staging_is_sized_from_the_largest_packed_piece() {
    // An expert's packed gate|up block (64 x 64 FP4, 2 KiB) is produced whole, so a 1 KiB base
    // staging buffer grows to 2 KiB and then copies the same bytes; a base above it is kept.
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    assert_eq!(p.staging_bytes(&ck, 1024), 2048);
    assert_eq!(p.staging_bytes(&ck, 1 << 20), 1 << 20);
    assert_eq!(load(&mut Host, &ck, &p, 2048).unwrap(), load(&mut Host, &ck, &p, 1 << 20).unwrap());
}

#[test]
fn a_staging_buffer_too_small_or_empty_fails_before_any_allocation() {
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    for (staging, want) in [(0, "the staging buffer must hold at least one byte"), (1024, "a packed or scale piece of 2048 bytes does not fit the 1024-byte staging buffer")] {
        let mut dev = Counting::default();
        let err = format!("{:#}", load(&mut dev, &ck, &p, staging).unwrap_err());
        assert!(err.contains(want), "{err}");
        assert_eq!((dev.allocs, dev.writes), (0, 0), "staging {staging}");
    }
}

#[test]
fn timed_ple_rows_take_one_row_from_each_heads_own_range() {
    // The tiny table's heads hold 11, 13, 17 and 19 rows (rows 0..60 of a 60-row table).
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    let t = &p.ple_table;
    assert_eq!(t.heads, vec![(0, 11), (11, 13), (24, 17), (41, 19)]);
    for seed in [1u64, 0x5eed, 0xfeed] {
        let rows = t.sample_rows(500, seed).unwrap();
        assert_eq!(rows.len(), 500 * 4);
        for (i, r) in rows.iter().enumerate() {
            let (first, n) = t.heads[i % 4];
            assert!((first..first + n).contains(r), "seed {seed:#x}: token {} head {} drew row {r}", i / 4, i % 4);
        }
        // Over 500 tokens every row of the smallest head comes up.
        let mut seen: Vec<u64> = rows.iter().step_by(4).copied().collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, (0..11).collect::<Vec<_>>(), "seed {seed:#x}");
        let mut out = vec![0u8; t.gather_size(500).unwrap().1 as usize];
        t.gather(&ck, &rows, &mut out).unwrap();
    }
    assert_eq!(t.gather_size(3).unwrap(), (12, 12 * 9));
    let err = format!("{:#}", t.gather_size(0).unwrap_err());
    assert!(err.contains("at least one token"), "{err}");
    let err = format!("{:#}", t.gather_size(usize::MAX / 2).unwrap_err());
    assert!(err.contains("overflow"), "{err}");
}

#[test]
fn admission_scratch_covers_the_copy_and_read_back_peaks() {
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let sm = samples(&p, &ck);
    // Read-back phase, worked out here from the samples: two copies of a stored sample, three of
    // a packed one (the GPU bytes, the checkpoint bytes, the unpacked rows).
    let read_back = sm.iter().map(|&(bi, pi, _, len)| match p.buffers[bi].pieces[pi] {
        sparkforge::load_plan::Piece::PackedFp4 { .. } => 3 * len,
        _ => 2 * len,
    }).max().unwrap();
    assert_eq!(read_back, 2 * 32 * 1024, "the largest sample is a 32 KiB stored tensor");
    assert_eq!(host_scratch_bytes(&p, &ck, 0, &sm), read_back.max(FILL_THREADS as u64 * 2048));
    // Copy phase: 1 MiB staging plus one 2 KiB packed block per fill thread.
    assert_eq!(host_scratch_bytes(&p, &ck, 1 << 20, &sm), (1 << 20) + FILL_THREADS as u64 * 2048);
    // Read-back phase: a 256 MiB packed sample holds the GPU bytes, the checkpoint bytes and the
    // unpacked rows at once, so it reserves 768 MiB.
    let gu = p.buffers.iter().position(|b| b.name == "layers.0.mlp.experts.gate_up.weight").unwrap();
    assert_eq!(host_scratch_bytes(&p, &ck, 0, &[(gu, 0, 0, 256 << 20)]), 768 << 20);
    // A stored-tensor sample holds two copies.
    let emb = p.buffers.iter().position(|b| b.name == "embed_tokens.weight").unwrap();
    assert_eq!(host_scratch_bytes(&p, &ck, 0, &[(emb, 0, 0, 256 << 20)]), 512 << 20);
}

#[test]
fn ple_metadata_rewritten_in_place_after_planning_fails_the_load_and_the_read_back() {
    // The plan captured head sizes [11, 13, 17, 19]; swapping the first two (and the second
    // offset) in place must not produce resident metadata that disagrees with the gather.
    let rewrite = |ck: &Checkpoint| {
        use std::io::{Seek, SeekFrom, Write};
        let emb = "model.language_model.layers.1.ple.ple_embedding";
        for (leaf, vals) in [("ngram_heads_vocab_sizes", [13i64, 11, 17, 19]), ("ngram_heads_offsets", [0i64, 13, 24, 41])] {
            let t = &ck.tensors[&format!("{emb}.{leaf}")];
            let mut f = std::fs::OpenOptions::new().write(true).open(&ck.shards[t.shard].path).unwrap();
            f.seek(SeekFrom::Start(t.start)).unwrap();
            f.write_all(&vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        }
    };
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    rewrite(&ck);
    let err = format!("{:#}", load(&mut Host, &ck, &p, 1 << 20).unwrap_err());
    assert!(err.contains("was modified since it was opened"), "{err}");

    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    let bufs = load(&mut Host, &ck, &p, 1 << 20).unwrap();
    rewrite(&ck);
    let err = format!("{:#}", verify(&mut Host, &ck, &p, &bufs).unwrap_err());
    assert!(err.contains("was modified since it was opened"), "{err}");
    let err = format!("{:#}", p.ple_table.gather(&ck, &[0], &mut [0u8; 9]).unwrap_err());
    assert!(err.contains("was modified since it was opened"), "{err}");
}

#[test]
fn admission_reserves_the_gathers_row_ids_instead_of_the_freed_scratch() {
    // codex-review fp:44b41fc11198 on #19. The timed disk-mode gather holds its rows twice
    // (pinned and on the GPU) and one u64 row ID per token and head. The load's scratch is freed by
    // then, so admission reserves the larger of the two phases. The old reservation summed the
    // gather buffers and the scratch, which misses the row IDs whenever they outgrow the scratch:
    // 128 MiB of IDs against 120 MiB of scratch at 1,048,576 tokens on the reference checkpoint.
    use sparkforge::load_plan::hybrid_overhead_bytes;
    use sparkforge::weights::{admit, HEADROOM_BYTES};
    use std::time::Duration;
    let (s, ck) = tiny();
    let p = plan(&ck, &s, PleMode::Disk).unwrap();
    let t = &p.ple_table;
    let scratch = host_scratch_bytes(&p, &ck, 0, &samples(&p, &ck));
    // 4,096 tokens x 4 heads x 9 bytes per row; 8 bytes of row ID per row.
    let tokens = 4096;
    let (rows, bytes) = t.gather_size(tokens).unwrap();
    assert_eq!((rows, bytes), (4 * 4096, 4 * 4096 * 9));
    let ids = rows as u64 * 8;
    assert_eq!(t.gather_peak_bytes(tokens).unwrap(), 2 * bytes + ids);
    assert!(ids > scratch, "this case needs the row IDs ({ids} B) to outgrow the scratch ({scratch} B)");
    let old = 2 * bytes + scratch;
    let peak = hybrid_overhead_bytes(&p, scratch, tokens).unwrap();
    assert_eq!(peak, 2 * bytes + ids);
    assert!(peak > old);

    // A memory limit between the old reservation and the true gather peak is refused.
    let lock = common::dir("gather-peak").join("admission.lock");
    let wait = Duration::from_secs(1);
    let between = p.bytes + old + HEADROOM_BYTES;
    drop(admit(&lock, p.bytes, old, || Some(between), wait).expect("the old reservation fits this limit"));
    let err = format!("{:#}", admit(&lock, p.bytes, peak, || Some(between), wait).err().expect("the gather peak does not fit"));
    assert!(err.contains("refusing to copy"), "{err}");
    assert!(admit(&lock, p.bytes, peak, || Some(p.bytes + peak + HEADROOM_BYTES), wait).is_ok());

    // One token: the scratch stays the peak. Resident mode never gathers.
    assert_eq!(hybrid_overhead_bytes(&p, scratch, 1).unwrap(), scratch);
    let r = plan(&ck, &s, PleMode::Resident).unwrap();
    assert_eq!(hybrid_overhead_bytes(&r, scratch, tokens).unwrap(), scratch);
    // Doubling the gathered bytes can overflow even when they fit a u64 once.
    let err = format!("{:#}", t.gather_peak_bytes(1 << 58).unwrap_err());
    assert!(err.contains("overflows"), "{err}");
}

#[test]
fn ple_reader_preserves_layout_and_rejects_modified_shards() {
    use sparkforge::load_plan::PleReader;

    let (spec, ck) = tiny();
    let table = plan(&ck, &spec, PleMode::Disk).unwrap().ple_table;
    let rows = [59, 14, 15, 59, 31, 0];
    let mut expected = vec![0; rows.len() * table.bytes_per_row()];
    table.gather(&ck, &rows, &mut expected).unwrap();

    for depth in [0, 1, 3, 256] {
        let mut reader = PleReader::new(depth).unwrap();
        if depth == 0 {
            assert_eq!(reader.backend(), "pread");
            assert!(reader.fallback_reason().is_none());
        } else if std::env::var_os("SPARKFORGE_TEST_REQUIRE_IO_URING").is_some() {
            assert_eq!(reader.backend(), "io_uring", "{:?}", reader.fallback_reason());
        }
        let mut out = vec![0xff; expected.len()];
        for _ in 0..2 {
            reader.gather(&table, &ck, &rows, &mut out).unwrap();
            assert_eq!(out, expected);
            out.fill(0xff);
        }
        assert!(reader.gather(&table, &ck, &[table.rows()], &mut out[..table.bytes_per_row()]).is_err());
    }

    let tensor = &ck.tensors[&table.shards[0][0]];
    let shard = &ck.shards[tensor.shard];
    std::fs::OpenOptions::new().write(true).open(&shard.path).unwrap().set_len(shard.len - 1).unwrap();
    let mut reader = PleReader::new(256).unwrap();
    let mut out = vec![0; table.bytes_per_row()];
    assert!(reader.gather(&table, &ck, &[0], &mut out).is_err());
}

/// A gather of more reads than the queue depth is split over the reader's threads: its bytes are the
/// serial gather's at every depth and thread count, and an error on any thread fails it.
#[test]
fn a_threaded_ple_gather_matches_the_serial_bytes_and_reports_any_threads_error() {
    use sparkforge::load_plan::PleReader;

    let (spec, ck) = tiny();
    let table = plan(&ck, &spec, PleMode::Disk).unwrap().ple_table;
    // Out of order, repeated, and across every shard; 1,000 rows are 2,000 reads.
    let rows: Vec<u64> = (0..1000u64).map(|i| (i * 37 + i / 7) % table.rows()).collect();
    let require = |reader: &PleReader, threads: u32| {
        if std::env::var_os("SPARKFORGE_TEST_REQUIRE_IO_URING").is_some() {
            assert_eq!((reader.backend(), reader.rings()), ("io_uring", threads as usize), "{:?}", reader.fallback_reason());
        }
    };
    for (depth, threads) in [(0, 4), (1, 3), (7, 16), (256, 1), (256, 2), (256, 12), (256, 16)] {
        let mut reader = PleReader::with_threads(depth, threads).unwrap();
        if depth != 0 {
            require(&reader, threads);
        }
        // Around one batch, around one batch per thread, and past both.
        for n in [0, 1, 3, 4, 127, 128, 129, 500, 1000] {
            let mut expected = vec![0; n * table.bytes_per_row()];
            table.gather(&ck, &rows[..n], &mut expected).unwrap();
            let mut out = vec![0xff; expected.len()];
            reader.gather(&table, &ck, &rows[..n], &mut out).unwrap();
            assert!(out == expected, "{n} rows at depth {depth} with {threads} threads");
        }
        let mut out = vec![0; rows.len() * table.bytes_per_row()];
        assert!(reader.gather(&table, &ck, &rows, &mut out[1..]).is_err(), "a short output");
        let mut bad = rows.clone();
        bad[999] = table.rows();
        assert!(reader.gather(&table, &ck, &bad, &mut out).is_err(), "a row past the table");
    }
    // The threads a gather runs on, two reads a row: one batch stays on one thread, two batches take
    // two, and a 16,384-token chunk of 16 rows a token takes every ring.
    let reader = PleReader::with_threads(256, 12).unwrap();
    require(&reader, 12);
    for (rows, threads) in [(0, 1), (16, 1), (128, 1), (129, 2), (256, 2), (262_144, 12)] {
        assert_eq!(reader.threads_for(&table, rows), threads.min(reader.rings().max(1)), "{rows} rows");
    }
    let serial = PleReader::with_threads(0, 12).unwrap();
    assert_eq!((serial.rings(), serial.threads_for(&table, 262_144)), (0, 1));
    assert!(PleReader::with_threads(256, 0).is_err());
    assert!(PleReader::with_threads(256, PleReader::MAX_THREADS + 1).is_err());
    assert_eq!(PleReader::workspace_bytes(0, 12), 0);
    assert_eq!(PleReader::workspace_bytes(256, 12), 12 * PleReader::WORKSPACE_BYTES);

    // Only the last row reads the last shard, whose scales now name a tensor too short for it: the
    // very last read, on the last thread, is the only invalid one.
    let mut short = plan(&ck, &spec, PleMode::Disk).unwrap().ple_table;
    let smallest = ck.tensors.values().min_by_key(|t| t.len()).unwrap().name.clone();
    *short.shards.last_mut().unwrap().last_mut().unwrap() = smallest;
    let mut rows: Vec<u64> = (0..1000u64).map(|i| i % table.rows_per_shard as u64).collect();
    let mut out = vec![0; rows.len() * table.bytes_per_row()];
    let mut reader = PleReader::with_threads(256, 4).unwrap();
    require(&reader, 4);
    reader.gather(&short, &ck, &rows, &mut out).unwrap();
    rows[999] = table.rows() - 1;
    let err = format!("{:#}", reader.gather(&short, &ck, &rows, &mut out).unwrap_err());
    assert!(err.contains("outside tensor"), "{err}");
    // The reader is still usable: the failed batch was never submitted.
    reader.gather(&table, &ck, &rows, &mut out).unwrap();

    // A file changed after it was opened fails the gather, as on one thread.
    let shard = &ck.shards[ck.tensors[&table.shards[0][0]].shard];
    std::fs::OpenOptions::new().write(true).open(&shard.path).unwrap().set_len(shard.len - 1).unwrap();
    assert!(reader.gather(&table, &ck, &rows, &mut out).is_err());
}

#[test]
fn decode_program_resolves_ple_from_the_checkpoint_module() {
    use sparkforge::engine::program::{DecodeProgram, Stage};
    let (spec, _) = tiny();
    let plan = sparkforge::plan::build(&spec, &sparkforge::target::GB10,
        &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] });
    let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
    assert_eq!(program.stages.iter().filter(|stage| matches!(stage.stage, Stage::Ple { .. }))
        .map(|stage| stage.stage).collect::<Vec<_>>(), [Stage::Ple { layer: 1 }]);
}

#[test]
fn decode_projection_stacks_preserve_bytes_and_checkpoint_row_order() {
    use sparkforge::engine::{binding::Buffer as Binding, program::Stage, weights::assemble};
    let (spec, ck) = tiny();
    let initial = plan(&ck, &spec, PleMode::Disk).unwrap();
    let total = initial.bytes;
    let slots = [
        (Stage::Gdn { layer: 0 }, "layers.0.linear_attn", "in_proj",
            &["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"][..]),
        (Stage::Qsa { layer: 3 }, "layers.3.self_attn", "in_proj",
            &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"][..]),
        (Stage::Moe { layer: 0 }, "layers.0.mlp", "shared_gate_up",
            &["shared_expert.gate_proj", "shared_expert.up_proj"][..]),
    ];
    let packed = assemble(&ck, initial, slots.iter().flat_map(|&(stage, _, stack, _)| {
        let names = if stack == "in_proj" { ["in_proj.weight", "in_proj.weight_scale"] }
            else { ["shared_gate_up.weight", "shared_gate_up.weight_scale"] };
        names.map(|name| Binding::Packed(stage, name))
    })).unwrap();
    assert_eq!(packed.bytes, total);
    let bufs = load(&mut Host, &ck, &packed, 1 << 20).unwrap();
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
    for (_, module, stack, members) in slots {
        for leaf in ["weight", "weight_scale"] {
            let dest = format!("{module}.{stack}.{leaf}");
            let index = packed.buffers.iter().position(|buf| buf.name == dest).unwrap();
            let mut expected = Vec::new();
            for member in members {
                let name = format!("{module}.{member}.{leaf}");
                assert!(packed.buffers.iter().all(|buf| buf.name != name));
                expected.extend(tensor(&ck, &format!("model.language_model.{name}")));
            }
            assert_eq!(bufs[index], expected, "{dest}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn decode_memory_allocates_and_zeroes_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_ALLOCATE_DECODE_ARENA").is_none() {
        return;
    }
    use sparkforge::engine::{binding::BoundDecode, memory::DecodeMemory, program::DecodeProgram};
    let (spec, ck) = tiny();
    let plan = sparkforge::plan::build(&spec, &sparkforge::target::GB10,
        &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] });
    let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
    let memory = DecodeMemory::prepare(&program, &BoundDecode::default(), &ck, PleMode::Disk, 128, 1, None).unwrap();
    let admission = memory.admit().unwrap();
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    assert_eq!(ctx.compute_capability().unwrap(), (12, 1));
    let stream = ctx.default_stream();
    let device = memory.allocate(&stream, &ck, &admission).unwrap();
    let bytes = stream.memcpy_dtov(&device.arena).unwrap();
    assert_eq!(bytes.len() as u64, memory.arena().bytes());
    assert!(bytes.iter().all(|&v| v == 0));
}

#[cfg(feature = "cuda")]
#[test]
fn decode_graph_replays_with_live_header_and_weight_addresses_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_CAPTURE_DECODE_GRAPH").is_none() {
        return;
    }
    use sparkforge::{
        codegen::{Generated, KernelEntry},
        engine::{
            binding::{BoundDecode, Buffer as Arg, Launch},
            graph::DecodeGraph,
            memory::DecodeMemory,
            program::{DecodeProgram, Stage},
        },
        runtime::Engine,
    };

    let (spec, ck) = tiny();
    let plan = sparkforge::plan::build(
        &spec,
        &sparkforge::target::GB10,
        &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] },
    );
    let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
    let entry = |name: &str, args| KernelEntry {
        entry: name.into(), file: "model.cu".into(), grid: [1, 1, 1],
        block: 1, dyn_smem: 0, status: "generated", args,
    };
    let generated = Generated {
        arch: plan.target.arch.into(),
        cache_key: "graph_fixture".into(),
        files: vec![("model.cu".into(), r#"
extern "C" __global__ void advance(unsigned *pos) { ++*pos; }
extern "C" __global__ void publish(const unsigned *pos, const unsigned char *weight, unsigned *out) {
    const unsigned char w = weight[0];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    *out = *pos + w;
}
"#.into())],
        kernels: vec![
            entry("advance", vec!["pos"]),
            entry("publish", vec!["pos", "weight", "out"]),
        ],
        // publish reads its weight before the wait and the position advance wrote after it.
        pdl: vec!["publish".into()],
    };
    let stage = Stage::Gdn { layer: 0 };
    let pos = Arg::Header("position");
    let weight = Arg::Weight(stage, "A_log");
    let out = Arg::Output(Stage::Head, "logits");
    let bound = BoundDecode {
        launches: vec![
            Launch { stage, kernel: &generated.kernels[0], args: vec![pos], pdl: false },
            Launch { stage: Stage::Head, kernel: &generated.kernels[1], args: vec![pos, weight, out], pdl: true },
        ],
        ..Default::default()
    };
    let memory = DecodeMemory::prepare(&program, &bound, &ck, PleMode::Disk, 128, 1, None).unwrap();
    let engine = Engine::load(&generated, "/usr/local/cuda/include").unwrap();
    let weight_byte = tensor(&ck, "model.language_model.layers.0.linear_attn.A_log")[0];
    // Plain edges, then publish behind a programmatic edge from advance: the same results.
    for pdl in [false, true] {
        let admission = memory.admit().unwrap();
        let stream = engine.ctx().new_stream().unwrap();
        let device = memory.allocate(&stream, &ck, &admission).unwrap();
        drop(admission);
        // Fixture kernels only access the first header u32, the first weight byte and the first
        // output u32. Capture keeps all three allocations live and only the graph accesses them.
        let mut graph = unsafe { DecodeGraph::capture(&engine, stream, &bound, &memory, device, pdl) }.unwrap();
        assert_eq!(graph.programmatic_edges(), usize::from(pdl));
        let read = |g: &mut DecodeGraph<'_>, arg| {
            u32::from_le_bytes(g.read(arg).unwrap()[..4].try_into().unwrap())
        };
        assert_eq!(read(&mut graph, pos), 0, "capture must not execute the step");
        graph.write_header("position", &41u32.to_le_bytes()).unwrap();
        unsafe { graph.replay() }.unwrap();
        unsafe { graph.replay() }.unwrap();
        assert_eq!(read(&mut graph, pos), 43);
        assert_eq!(read(&mut graph, out), 43 + u32::from(weight_byte));
        graph.write_header("position", &7u32.to_le_bytes()).unwrap();
        unsafe { graph.replay() }.unwrap();
        assert_eq!(read(&mut graph, out), 8 + u32::from(weight_byte));
    }
}

/// The tiny hybrid config at the shapes the fused decode program takes (hidden 256: four streams
/// of 256 for the HyperConnection down kernel, a 256-wide head).
fn decodable_tiny_config() -> serde_json::Value {
    use serde_json::json;
    let mut config = common::tiny_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for (name, value) in [
        ("hidden_size", 256), ("head_dim", 128), ("moe_intermediate_size", 64),
        ("shared_expert_intermediate_size", 64), ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128), ("indexer_head_dim", 128),
        ("hc_lowrank", 16), ("eos_token_id", 0),
    ] {
        text.insert(name.into(), json!(value));
    }
    text.get_mut("rope_parameters").unwrap()["mrope_section"] = json!([8, 4, 4]);
    config
}

#[test]
fn decode_memory_counts_a_prompt_chunk_and_refuses_one_with_missing_kernels() {
    use sparkforge::engine::{memory::{gather_bytes, DecodeMemory}, prefill::ChunkPlan, program::DecodeProgram};
    let mut config = decodable_tiny_config();
    // The grouped prefill GEMMs need expert widths of whole 128s.
    for width in ["moe_intermediate_size", "shared_expert_intermediate_size"] {
        config["text_config"][width] = serde_json::json!(128);
    }
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&spec, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid("chunk_memory", &config, &ts, &common::TINY_VOCAB_SIZES);
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let (spec, ck) = (spec_from_checkpoint(&resolved, None, None).unwrap(), Checkpoint::open_dir(&resolved).unwrap());
    let plan = sparkforge::plan::build(&spec, &sparkforge::target::GB10,
        &sparkforge::plan::PlanOpts { prefill_tokens: 4096, ctx: 128, verify_rows: vec![] });
    let generated = sparkforge::codegen::generate(&plan);
    let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
    let bound = program.bind(&generated).unwrap();
    let chunk = || ChunkPlan::new(&program, &bound, 4096).unwrap();
    let prepare = |mode, chunk| DecodeMemory::prepare(&program, &bound, &ck, mode, 128, 1, chunk).unwrap();

    // Resident rows need no gather, so only the chunk's own buffers are added.
    let resident = prepare(PleMode::Resident, Some(chunk())).total_bytes() - prepare(PleMode::Resident, None).total_bytes();
    assert_eq!(resident, chunk().bytes().unwrap());
    // On disk the gather runs after the load, so the total takes the larger of the two. This
    // table's rows are small: the load's staging buffer is the larger.
    let disk = prepare(PleMode::Disk, Some(chunk()));
    let (weights, table) = (disk.weights(), &disk.weights().ple_table);
    let scratch = host_scratch_bytes(weights, &ck, weights.staging_bytes(&ck, sparkforge::weights::STAGING_BYTES), &samples(weights, &ck));
    let gather = gather_bytes(table, Some(&chunk())).unwrap();
    assert!(gather < scratch);
    assert_eq!(disk.total_bytes(), weights.bytes + disk.arena().bytes() + chunk().bytes().unwrap() + scratch);
    // Four rows a token, held twice, and their eight-byte IDs; 128 KiB a ring.
    assert_eq!(gather, 4096 * 4 * (2 * table.bytes_per_row() as u64 + 8) + 12 * (128 << 10));
    assert_eq!(gather_bytes(table, None).unwrap(), 4 * (2 * table.bytes_per_row() as u64 + 8) + (128 << 10));

    let error = disk.admit().map(drop).unwrap_err().to_string();
    assert!(error.contains("no chunk kernels for: GDN"), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn flash_next_generate_replays_complete_graph_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }

    let config = decodable_tiny_config();
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&spec, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid("generate", &config, &ts, &common::TINY_VOCAB_SIZES);
    let file = dir.join("model.safetensors");
    let mut checkpoint = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(checkpoint[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&checkpoint[8..header_end]).unwrap();
    // Keep the non-PLE blocks at zero. The sign from the first hashed PLE row and the oldest
    // dilated PLE convolution tap selects between two output tokens.
    let bf16_one = 0x3f80u16.to_le_bytes();
    for (name, dtype, _) in ts {
        let offsets = &header[&name]["data_offsets"];
        let start = header_end + offsets[0].as_u64().unwrap() as usize;
        let end = header_end + offsets[1].as_u64().unwrap() as usize;
        let values = &mut checkpoint[start..end];
        if dtype != "I64" {
            values.fill(0);
        }
        if name.ends_with(".weight_scale_2") || name.ends_with(".input_scale") {
            values.copy_from_slice(&1.0f32.to_le_bytes());
        } else if dtype == "U8" && name.ends_with(".weight_scale") {
            values.fill(127); // MXFP8 unit E8M0 scale.
        } else if name.ends_with(".layer_multipliers") {
            for (word, multiplier) in values.chunks_exact_mut(8).zip([1i64, 2, 3]) {
                word.copy_from_slice(&multiplier.to_le_bytes());
            }
        } else if name.ends_with(".ngram_embedding.shard_0.weight") {
            for (row, weights) in values.chunks_exact_mut(8).enumerate() {
                weights[0] = if row % 2 == 0 { 0x4 } else { 0xc }; // FP4 +2 or -2.
            }
        } else if name.contains(".ngram_embedding.") && name.ends_with(".weight_scale") {
            values.fill(0x38); // E4M3 unit scale.
        } else if name.ends_with(".ple.value_proj.weight") {
            values[..2].copy_from_slice(&bf16_one);
        } else if name.ends_with(".ple.conv1d.weight") {
            for stream in 0..spec.hybrid.as_ref().unwrap().hc.streams as usize {
                let offset = stream * spec.hidden as usize * 8;
                values[offset..offset + 2].copy_from_slice(&0x3e00u16.to_le_bytes()); // 1/8.
            }
        } else if name == "lm_head.weight" {
            let row_bytes = 2 * spec.hidden as usize;
            values[17 * row_bytes..][..2].copy_from_slice(&bf16_one);
            values[29 * row_bytes..][..2].copy_from_slice(&0xbf80u16.to_le_bytes());
        }
    }
    std::fs::write(&file, checkpoint).unwrap();
    let run = |extra: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge"))
        .arg("generate").arg(&dir)
        .args(["--tokens", "1,2,3,0,5,6,7,8,9,10,11,12", "--steps", "3"])
        .args(extra)
        .output().unwrap();
    // This model has no prompt kernels, which is an error rather than a slow run.
    let refused = run(&[]);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success() && stderr.contains("--token-by-token") && stderr.contains("a prompt chunk needs a"), "{stderr}");
    let generate = |extra: &[&str]| {
        let result = run(&[extra, &["--token-by-token"]].concat());
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stdout}\n{stderr}");
        // Every launch after the first waits behind a programmatic edge, or none with --no-pdl.
        let pdl = stdout.lines().find_map(|line| line.strip_prefix("PDL: ")).unwrap();
        let [edges, launches] = [0, 2].map(|i| pdl.split(' ').nth(i).unwrap().parse::<usize>().unwrap());
        assert_eq!(edges, if extra.contains(&"--no-pdl") { 0 } else { launches - 1 }, "{pdl}");
        let ids = stdout.lines().find_map(|line| line.strip_prefix("output ids: ")).unwrap();
        serde_json::from_str::<Vec<u32>>(ids).unwrap()
    };
    // Rows 4, 9, and 7 give signs +, -, -. At position 12 the tap from position 3 (an EOS)
    // is positive, making the second result positive too.
    assert_eq!(generate(&[]), [17, 17, 29]);
    assert_eq!(generate(&["--no-pdl"]), [17, 17, 29]);
    let seeded = ["--temperature", "64", "--seed", "4294967297"];
    let sampled = generate(&seeded);
    assert_eq!(sampled.len(), 3);
    assert!(sampled.iter().all(|&t| t < spec.vocab));
    assert_eq!(sampled, generate(&seeded));
    assert_eq!(sampled, generate(&[&seeded[..], &["--no-pdl"]].concat()));
    assert_ne!(sampled, generate(&["--temperature", "64", "--seed", "1"]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn ple_worker_hands_off_planar_rows_and_drains_cancelled_steps() {
    use sparkforge::load_plan::PleReader;
    use sparkforge::ple_worker::{PleStep, PleWorker};
    use std::sync::Arc;

    let (spec, checkpoint) = tiny();
    let table = plan(&checkpoint, &spec, PleMode::Disk).unwrap().ple_table;
    let rows = vec![59, 15, 0, 59];
    let bytes = rows.len() * table.bytes_per_row();
    let mut expected = vec![0; bytes];
    table.gather(&checkpoint, &rows, &mut expected).unwrap();
    let reader = PleReader::new(256).unwrap();
    if std::env::var_os("SPARKFORGE_TEST_REQUIRE_IO_URING").is_some() {
        assert_eq!(reader.backend(), "io_uring", "{:?}", reader.fallback_reason());
    }
    let mut worker = PleWorker::new(Arc::new(checkpoint), table, reader).unwrap();
    let first = PleStep { request_epoch: 1, sequence: 0 };
    let next = PleStep { request_epoch: 2, sequence: 0 };
    drop(worker.submit(first, vec![42; rows.len()], vec![0; bytes]).unwrap());

    assert!(worker.submit(next, vec![60; rows.len()], vec![0; bytes]).unwrap().wait().is_err());
    let (step, staging) = worker.submit(next, rows, vec![0; bytes]).unwrap().wait().unwrap();
    assert_eq!(step, next);
    assert_eq!(staging, expected);
}

/// The tiny checkpoint widened to hidden 512 (the narrowest row the 12-bit form holds) with a
/// vocabulary of 8,192, so the packed head takes more than one piece. `head(row, col)` gives
/// `lm_head.weight`'s BF16 bits.
fn tiny_wide(name: &str, head: impl Fn(usize, usize) -> u16) -> (ModelSpec, Checkpoint) {
    let mut config = common::tiny_config();
    let text = config["text_config"].as_object_mut().unwrap();
    text.insert("hidden_size".into(), serde_json::json!(512));
    text.insert("vocab_size".into(), serde_json::json!(8192));
    let s = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let d = common::write_hybrid(name, &config, &ts, &common::TINY_VOCAB_SIZES);
    let file = d.join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    let start = header_end + header[HEAD]["data_offsets"][0].as_u64().unwrap() as usize;
    for (i, v) in bytes[start..start + 8192 * 512 * 2].chunks_exact_mut(2).enumerate() {
        v.copy_from_slice(&head(i / 512, i % 512).to_le_bytes());
    }
    std::fs::write(&file, bytes).unwrap();
    let dir = resolve_checkpoint_dir(&d).unwrap();
    (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap())
}

const HEAD: &str = "lm_head.weight";

/// A head like a trained one: each row's exponents within a few values of its own centre, every
/// mantissa and both signs.
fn trained(row: usize, col: usize) -> u16 {
    let exponent = 112 + (row % 9) + (col * 7 + row) % 6;
    ((col + row) % 2 << 15 | exponent << 7 | (col * 37 + row * 11) % 128) as u16
}

fn head_bindings() -> [sparkforge::engine::binding::Buffer; 3] {
    use sparkforge::engine::{binding::Buffer as Binding, program::Stage};
    ["lm_head.weight.bf12", "lm_head.weight.bf12_table", "lm_head.weight.bf12_escapes"].map(|name| Binding::Packed(Stage::Head, name))
}

#[test]
fn a_head_bound_in_12_bits_loads_as_three_buffers_sized_from_its_header() {
    use sparkforge::bf12;
    use sparkforge::engine::weights::assemble;
    let (n, k) = (8192, 512);
    // Escapes in the first and the last column, a row at the limit, zeros and subnormals.
    let (spec, ck) = tiny_wide("load-plan-bf12", |row, col| match (row, col) {
        (0, 0) => 0x0000,
        (8191, 511) => 0x8001,
        (5, c) if c % 8 == 3 => [0x0000, 0x8000, 0x0001, 0x007f][c / 8 % 4],
        _ => trained(row, col),
    });
    let initial = plan(&ck, &spec, PleMode::Disk).unwrap();
    let stored = initial.bytes;
    assert_eq!(buffer(&initial, "lm_head.weight").bytes, (n * k * 2) as u64);
    assert!(!initial.buffers.iter().any(|b| b.name.contains("bf12")), "nothing is packed unless a kernel binds it");
    let packed = assemble(&ck, initial, head_bindings()).unwrap();
    // Sizes from the shape alone: 1.5 bytes a weight, 8 bytes a row and a closing entry, one
    // escape entry per 512 weights.
    let sizes = [("lm_head.weight.bf12", n * k * 3 / 2), ("lm_head.weight.bf12_table", 8 * (n + 1)), ("lm_head.weight.bf12_escapes", 4 * n)];
    for (name, bytes) in sizes {
        assert_eq!(buffer(&packed, name).bytes, bytes as u64, "{name}");
    }
    assert!(!packed.buffers.iter().any(|b| b.name == "lm_head.weight"));
    assert!(buffer(&packed, "lm_head.weight.bf12").pieces.len() > 1, "the rows pack in pieces");
    assert_eq!(packed.bytes, stored - (n * k * 2) as u64 + sizes.iter().map(|s| s.1 as u64).sum::<u64>());
    assert_eq!(packed.bytes, packed.buffers.iter().map(|b| b.bytes).sum::<u64>());
    // The planned bytes are the bytes allocated, and the read-back unpacks to the stored tensor.
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    // One read of the matrix fills all three buffers: the tables come from the rows as packed.
    let mut pass = sparkforge::load_plan::Bf12Pass::default();
    let mut bufs = sparkforge::load_plan::load_in(&mut Host, &ck, &packed, staging, 1 << 20, &mut pass).unwrap();
    assert_eq!(pass.source_bytes(), (n * k * 2) as u64, "the head is read once to pack it");
    assert_eq!(bufs.iter().map(|b| b.len() as u64).sum::<u64>(), packed.bytes);
    // The scratch admission counts covers what the pass holds: 32 bytes a row and the escape entries.
    let plain = plan(&ck, &spec, PleMode::Disk).unwrap();
    let scratch = |p: &LoadPlan| host_scratch_bytes(p, &ck, 1 << 20, &samples(p, &ck));
    assert!(scratch(&packed) >= scratch(&plain) + (32 * n + 4 * n) as u64, "{} against {}", scratch(&packed), scratch(&plain));
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
    // The same, checked here with the unpacker alone.
    let at = |name: &str| packed.buffers.iter().position(|b| b.name == name).unwrap();
    let (rows, table, escapes) = (at("lm_head.weight.bf12"), at("lm_head.weight.bf12_table"), at("lm_head.weight.bf12_escapes"));
    let words = |b: &[u8]| b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<u32>>();
    let p = bf12::Packed { layout: bf12::Layout::ByLane, n, k, rows: bufs[rows].clone(), table: words(&bufs[table]), escapes: words(&bufs[escapes]) };
    assert_eq!((p.escape_count(), p.row(5).1.len()), (2 + bf12::ROW_ESCAPES, bf12::ROW_ESCAPES));
    assert_eq!((p.row(0).1, p.row(8191).1), (&[0u32][..], &[511 << 16 | 0x8001][..]));
    let unpacked: Vec<u8> = bf12::unpack(&p).unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(unpacked == tensor(&ck, HEAD), "the unpacked head differs from the checkpoint");
    // A flipped bit in any of the three buffers fails the read-back.
    for (buf, byte) in [(rows, 3), (rows, n * k * 3 / 2 - 1), (table, 4 + 2), (escapes, 1)] {
        bufs[buf][byte] ^= 0x80;
        assert!(verify(&mut Host, &ck, &packed, &bufs).is_err(), "buffer {} byte {byte}", packed.buffers[buf].name);
        bufs[buf][byte] ^= 0x80;
    }
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
}

#[test]
fn a_head_that_does_not_fit_12_bits_fails_the_load_by_name() {
    use sparkforge::engine::weights::assemble;
    // Row 9 has 65 weights outside its window: one over the limit.
    let (spec, ck) = tiny_wide("load-plan-bf12-over", |row, col| if row == 9 && col < 65 { 0 } else { trained(row, col) });
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap();
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    let e = format!("{:#}", load(&mut Host, &ck, &packed, staging).unwrap_err());
    assert!(e.contains(&format!("{HEAD}: row 9 has 65 weights")) && e.contains("limit of 64") && e.contains("--bf16-storage checkpoint"), "{e}");
    // More escapes than the table's one per 512 weights, each row under its limit.
    let (spec, ck) = tiny_wide("load-plan-bf12-full", |row, col| if col < 2 { 0 } else { trained(row, col) });
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap();
    // The load stops at the first escape past the table, so the pass never holds more entries
    // than the table it would build (and admission counts for).
    let mut pass = sparkforge::load_plan::Bf12Pass::default();
    let e = format!("{:#}", sparkforge::load_plan::load_in(&mut Host, &ck, &packed, staging, 1 << 20, &mut pass).unwrap_err());
    assert!(e.contains(&format!("{HEAD}: at least 819")) && e.contains("above the 8192 the 12-bit escape table holds") && e.contains("--bf16-storage checkpoint"), "{e}");
    assert!(pass.retained_escapes() <= 8192, "{} escape entries kept", pass.retained_escapes());
    assert!(pass.source_bytes() < (8192 * 512 * 2) as u64, "the load stopped before reading the whole head");
    // A pass is one load's: used again, it starts from nothing instead of counting twice.
    let (spec, ck) = tiny_wide("load-plan-bf12-twice", |row, col| if col == 0 && row % 2 == 0 { 0 } else { trained(row, col) });
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap();
    for _ in 0..2 {
        sparkforge::load_plan::load_in(&mut Host, &ck, &packed, staging, 1 << 20, &mut pass).unwrap();
        assert_eq!((pass.retained_escapes(), pass.source_bytes()), (4096, 8192 * 512 * 2));
    }
}

#[test]
fn a_matrix_too_narrow_for_12_bits_is_refused_when_it_is_bound() {
    use sparkforge::engine::weights::assemble;
    let (spec, ck) = tiny();
    let e = format!("{:#}", assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap_err());
    assert!(e.contains(HEAD) && e.contains("multiple of 512, got 64"), "{e}");
}

#[test]
fn the_three_buffers_load_in_any_order_at_the_exact_escape_limit() {
    use sparkforge::engine::weights::assemble;
    // One escape in every row: 8,192, exactly what the table holds.
    let (spec, ck) = tiny_wide("load-plan-bf12-order", |row, col| if col == row % 512 { 0 } else { trained(row, col) });
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap();
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    let names = ["lm_head.weight.bf12", "lm_head.weight.bf12_table", "lm_head.weight.bf12_escapes"];
    let at = |p: &LoadPlan, name: &str| p.buffers.iter().position(|b| b.name == name).unwrap();
    let reference = load(&mut Host, &ck, &packed, staging).unwrap();
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        // The same plan with the three buffers moved to the front in this order.
        let mut p = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), head_bindings()).unwrap();
        let mut front: Vec<_> = order.iter().map(|&i| p.buffers[at(&p, names[i])].clone()).collect();
        p.buffers.retain(|b| !names.contains(&b.name.as_str()));
        front.append(&mut p.buffers);
        p.buffers = front;
        let bufs = load(&mut Host, &ck, &p, staging).unwrap_or_else(|e| panic!("{order:?}: {e:#}"));
        verify(&mut Host, &ck, &p, &bufs).unwrap_or_else(|e| panic!("{order:?}: {e:#}"));
        for name in names {
            assert!(bufs[at(&p, name)] == reference[at(&packed, name)], "{order:?}: {name}");
        }
    }
}

/// Rewrites tensor `name` of the single-file checkpoint in `dir` with `bits(row, col)` (BF16).
fn rewrite_bf16(dir: &std::path::Path, name: &str, bits: impl Fn(usize, usize) -> u16) {
    let file = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    let t = &header[name];
    let k = t["shape"][1].as_u64().unwrap() as usize;
    let (a, b) = (t["data_offsets"][0].as_u64().unwrap() as usize, t["data_offsets"][1].as_u64().unwrap() as usize);
    for (i, v) in bytes[header_end + a..header_end + b].chunks_exact_mut(2).enumerate() {
        v.copy_from_slice(&bits(i / k, i % k).to_le_bytes());
    }
    std::fs::write(&file, bytes).unwrap();
}

const MIX0: &str = "layers.0.attn_hyper_connection";
const MIXF: &str = "hyper_connection_mixer";

/// The tiny checkpoint at hidden `hidden` with the head and every mixer's down and injection
/// matrices trained-like, those two with escapes in a stream's first and last columns.
fn tiny_mixers(name: &str, hidden: usize) -> (ModelSpec, Checkpoint) {
    let mut config = common::tiny_config();
    let text = config["text_config"].as_object_mut().unwrap();
    text.insert("hidden_size".into(), serde_json::json!(hidden));
    let s = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let d = common::write_hybrid(name, &config, &ts, &common::TINY_VOCAB_SIZES);
    let res = 4 * hidden;
    for (t, ..) in ts.iter().filter(|t| t.0.ends_with("input_mix_weight_down.weight") || t.0.ends_with("block_inject_weight.weight")) {
        let rows = if t.ends_with("down.weight") { 8 } else { 4 };
        rewrite_bf16(&d, t, |row, col| match (row, col) {
            (0, 0) => 0x0000,
            (r, c) if r == rows - 1 && c == res - 1 => 0x8001,
            (0, c) if c == hidden => 0x0001,
            _ => trained(row, col),
        });
    }
    rewrite_bf16(&d, HEAD, trained);
    let dir = resolve_checkpoint_dir(&d).unwrap();
    (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap())
}

/// The 12-bit bindings of a mixer stage's down matrix and, unless it is the final mixer, its
/// injection matrix: by thread, as the 12-bit down kernel binds them.
fn mixer_bindings(stage: sparkforge::engine::program::Stage) -> Vec<sparkforge::engine::binding::Buffer> {
    use sparkforge::engine::{binding::Buffer as Binding, program::Stage};
    let mut v = vec![
        "input_mix_weight_down.weight.bf12_by_thread", "input_mix_weight_down.weight.bf12_table", "input_mix_weight_down.weight.bf12_escapes",
    ];
    if stage != Stage::MixFinal {
        v.extend(["block_inject_weight.weight.bf12_by_thread", "block_inject_weight.weight.bf12_table", "block_inject_weight.weight.bf12_escapes"]);
    }
    v.into_iter().map(|name| Binding::Packed(stage, name)).collect()
}

#[test]
fn a_mixers_down_and_injection_matrices_load_by_thread_as_six_buffers() {
    use sparkforge::bf12::{self, Layout};
    use sparkforge::engine::{program::Stage, weights::assemble};
    // A 512-wide residual: 4 streams of hidden 128; 8 down rows, 4 injection rows.
    let (spec, ck) = tiny_mixers("load-plan-bf12-mixer", 128);
    let k = 512;
    let initial = plan(&ck, &spec, PleMode::Disk).unwrap();
    let stored = initial.bytes;
    let bindings: Vec<_> = mixer_bindings(Stage::MixAttention { layer: 0 }).into_iter().chain(mixer_bindings(Stage::MixFinal)).collect();
    let packed = assemble(&ck, initial, bindings).unwrap();
    let mut matrices = vec![];
    for (module, tensor, n) in [(MIX0, "input_mix_weight_down.weight", 8), (MIX0, "block_inject_weight.weight", 4), (MIXF, "input_mix_weight_down.weight", 8)] {
        let name = format!("{module}.{tensor}");
        assert!(!packed.buffers.iter().any(|b| b.name == name), "{name} is replaced");
        assert!(!packed.buffers.iter().any(|b| b.name == format!("{name}.bf12")), "{name} has no by-lane rows");
        for (suffix, bytes) in [(".bf12_by_thread", n * k * 3 / 2), (".bf12_table", 8 * (n + 1)), (".bf12_escapes", 4 * (n * k / 512))] {
            assert_eq!(buffer(&packed, &format!("{name}{suffix}")).bytes, bytes as u64, "{name}{suffix}");
        }
        matrices.push((name, n));
    }
    // The other mixers keep their stored matrices; only the six (and three) bound buffers changed.
    assert!(packed.buffers.iter().any(|b| b.name == "layers.0.mlp_hyper_connection.input_mix_weight_down.weight"));
    let saved: u64 = matrices.iter().map(|(_, n)| (n * k * 2 - n * k * 3 / 2 - 8 * (n + 1) - 4 * (n * k / 512)) as u64).sum();
    assert_eq!(packed.bytes, stored - saved);
    assert_eq!(packed.bytes, packed.buffers.iter().map(|b| b.bytes).sum::<u64>());
    // One read of each matrix fills its three buffers.
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    let mut pass = sparkforge::load_plan::Bf12Pass::default();
    let mut bufs = sparkforge::load_plan::load_in(&mut Host, &ck, &packed, staging, 1 << 20, &mut pass).unwrap();
    assert_eq!(pass.source_bytes(), matrices.iter().map(|(_, n)| (n * k * 2) as u64).sum::<u64>());
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
    let at = |name: &str| packed.buffers.iter().position(|b| b.name == name).unwrap();
    let words = |b: &[u8]| b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<u32>>();
    for (name, n) in &matrices {
        let (rows, table, escapes) = (at(&format!("{name}.bf12_by_thread")), at(&format!("{name}.bf12_table")), at(&format!("{name}.bf12_escapes")));
        let p = bf12::Packed { layout: Layout::ByThread, n: *n, k, rows: bufs[rows].clone(), table: words(&bufs[table]), escapes: words(&bufs[escapes]) };
        assert_eq!(p.escape_count(), 3, "{name}: a zero, a subnormal and a stream's first column");
        let full = format!("model.language_model.{name}");
        assert!(bf12::unpack(&p).unwrap().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>() == tensor(&ck, &full), "{name}");
        // Read as if packed by lane, the rows are not the matrix.
        let lane = bf12::Packed { layout: Layout::ByLane, ..p };
        assert!(bf12::unpack(&lane).map_or(true, |w| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>() != tensor(&ck, &full)), "{name}");
        // A flipped bit in any of the three buffers fails the read-back.
        for (buf, byte) in [(rows, 3), (rows, n * k * 3 / 2 - 1), (table, 4 + 2), (escapes, 1)] {
            bufs[buf][byte] ^= 0x80;
            assert!(verify(&mut Host, &ck, &packed, &bufs).is_err(), "{name}: buffer {} byte {byte}", packed.buffers[buf].name);
            bufs[buf][byte] ^= 0x80;
        }
    }
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
}

#[test]
fn the_head_loads_by_lane_beside_mixers_by_thread() {
    use sparkforge::engine::{program::Stage, weights::assemble};
    // Hidden 512: the head is 512 wide (by lane), the residual 2,048 (by thread).
    let (spec, ck) = tiny_mixers("load-plan-bf12-both", 512);
    let bindings: Vec<_> = head_bindings().into_iter().chain(mixer_bindings(Stage::MixMoe { layer: 0 })).collect();
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), bindings).unwrap();
    let rows = |name: &str| match &buffer(&packed, name).pieces[0] {
        sparkforge::load_plan::Piece::Bf12Rows { layout, .. } => *layout,
        p => panic!("{name}: {p:?}"),
    };
    assert_eq!(rows("lm_head.weight.bf12"), sparkforge::bf12::Layout::ByLane);
    assert_eq!(rows("layers.0.mlp_hyper_connection.input_mix_weight_down.weight.bf12_by_thread"), sparkforge::bf12::Layout::ByThread);
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    let bufs = load(&mut Host, &ck, &packed, staging).unwrap();
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
    // One matrix bound both ways is refused.
    use sparkforge::engine::binding::Buffer as Binding;
    let both = [Binding::Packed(Stage::Head, "lm_head.weight.bf12"), Binding::Packed(Stage::Head, "lm_head.weight.bf12_by_thread")];
    let e = format!("{:#}", assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), both).unwrap_err());
    assert!(e.contains("lm_head.weight is bound in the 12-bit form both by lane and by thread"), "{e}");
}

/// The tiny checkpoint with every routed-expert scale byte made a normal E4M3 (exponent 7, its
/// mantissa kept), and `down_byte` written into the first `down_proj` scale byte of layer 0's expert
/// 1 when given. The tiny writer's scale bytes cycle through 0..127, zeros and subnormals included.
fn tiny_with_expert_scales(name: &str, down_byte: Option<u8>) -> Checkpoint {
    let (_, ck) = tiny();
    let path = ck.shards[0].path.clone();
    let mut bytes = std::fs::read(&path).unwrap();
    for (n, t) in &ck.tensors {
        if n.contains(".mlp.experts.") && n.ends_with(".weight_scale") {
            assert_eq!(ck.shards.len(), 1);
            for b in &mut bytes[t.start as usize..(t.start + t.len()) as usize] {
                *b = 0x38 | (*b & 7);
            }
        }
    }
    if let Some(v) = down_byte {
        bytes[ck.tensors[&format!("{L0}.1.down_proj.weight_scale")].start as usize] = v;
    }
    let d = common::dir(name);
    std::fs::write(d.join("model.safetensors"), &bytes).unwrap();
    std::fs::copy(ck.dir.join("config.json"), d.join("config.json")).unwrap();
    Checkpoint::open(&d).unwrap()
}

#[test]
fn one_subnormal_down_scale_is_counted_for_its_layer_and_still_loads() {
    let (s, _) = tiny();
    let ck = tiny_with_expert_scales("load-plan-subnormal-scale", Some(0x03));
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let mut pass = sparkforge::load_plan::Bf12Pass::default();
    let bufs = sparkforge::load_plan::load_in(&mut Host, &ck, &p, 1 << 20, 1 << 20, &mut pass).unwrap();
    let counts = pass.nonnormal_scales();
    let groups: Vec<&str> = counts.keys().map(String::as_str).collect();
    assert_eq!(groups, ["layers.0.mlp.experts", "layers.1.mlp.experts", "layers.2.mlp.experts", "layers.3.mlp.experts", "mtp.layers.0.mlp.experts"]);
    assert_eq!(counts["layers.0.mlp.experts"], 1);
    assert!(counts.iter().filter(|(g, _)| *g != "layers.0.mlp.experts").all(|(_, &n)| n == 0), "{counts:?}");
    // Decode is unchanged: down.scale holds (I/16 = 2 blocks, H = 64 rows) per expert, so expert 1's
    // row 0, block 0 is byte 128, and the GEMV reads it as 3 x 2^-9.
    let down = &bufs[p.buffers.iter().position(|b| b.name == "layers.0.mlp.experts.down.scale").unwrap()];
    assert_eq!(sparkforge::fp4::s0e5m3(down[128]), 3.0 * 2f32.powi(-9));
}

#[test]
fn only_normal_expert_scales_count_zero() {
    let (s, _) = tiny();
    let ck = tiny_with_expert_scales("load-plan-normal-scales", None);
    let p = plan(&ck, &s, PleMode::Resident).unwrap();
    let mut pass = sparkforge::load_plan::Bf12Pass::default();
    sparkforge::load_plan::load_in(&mut Host, &ck, &p, 1 << 20, 1 << 20, &mut pass).unwrap();
    let counts = pass.nonnormal_scales();
    assert_eq!(counts.len(), 5);
    assert!(counts.values().all(|&n| n == 0), "{counts:?}");
}

#[test]
fn the_normal_test_matches_every_e4m3_byte() {
    // Every finite non-negative E4M3 byte: normal exactly when its exponent field is nonzero.
    for b in 0u8..0x7f {
        let normal = (b >> 3) & 0xf != 0;
        assert_eq!(sparkforge::repack::s0e5m3_is_normal(e4m3_to_s0e5m3(b).unwrap()), normal, "{b:#04x}");
    }
}

/// The weight bindings of `storage`'s decode program for `spec`, as `DecodeMemory::prepare` hands
/// them to `assemble`.
fn decode_bindings(spec: &ModelSpec, storage: sparkforge::plan::Bf16Storage) -> Vec<sparkforge::engine::binding::Buffer> {
    use sparkforge::engine::program::DecodeProgram;
    let p = sparkforge::plan::build_stored(spec, &sparkforge::target::GB10, &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] }, storage).unwrap();
    let g = sparkforge::codegen::generate(&p);
    let program = DecodeProgram::build(&p, 1).unwrap();
    let bound = program.bind(&g).unwrap();
    bound.launches.iter().flat_map(|l| l.args.iter().copied()).collect()
}

#[test]
fn under_auto_a_kept_head_loads_as_stored_beside_packed_mixers() {
    use sparkforge::engine::{binding::Buffer as Binding, program::{DecodeProgram, Stage}, weights::assemble};
    use sparkforge::plan::Bf16Storage;
    // Hidden 256: the head (K = 256) has no by-lane layout, so `auto` keeps it; the residual of
    // 1,024 gets the 12-bit down kernel. The mixer matrices are trained-like so they pack.
    let config = decodable_tiny_config();
    let s = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let d = common::write_hybrid("load-plan-auto", &config, &ts, &common::TINY_VOCAB_SIZES);
    for (t, ..) in ts.iter().filter(|t| t.0.ends_with("input_mix_weight_down.weight") || t.0.ends_with("block_inject_weight.weight")) {
        rewrite_bf16(&d, t, |row, col| if (row, col) == (0, 0) { 0 } else { trained(row, col) });
    }
    let dir = resolve_checkpoint_dir(&d).unwrap();
    let (spec, ck) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
    // The production path: plan, source, decode program, binding (`DecodeMemory::prepare`).
    let p = sparkforge::plan::build_stored(&spec, &sparkforge::target::GB10, &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] }, Bf16Storage::Auto).unwrap();
    let g = sparkforge::codegen::generate(&p);
    let program = DecodeProgram::build(&p, 1).unwrap();
    let bound = program.bind(&g).unwrap();
    let bindings: Vec<Binding> = bound.launches.iter().flat_map(|l| l.args.iter().copied()).collect();
    assert!(bindings.contains(&Binding::Weight(Stage::Head, "lm_head.weight")), "the head binds its stored matrix");
    assert!(!bindings.iter().any(|b| matches!(b, Binding::Packed(Stage::Head, _))), "and nothing packed");
    let mixers: Vec<Stage> = bound.launches.iter().filter(|l| l.kernel.entry.starts_with("gemv_hc_down")).map(|l| l.stage).collect();
    assert!(!mixers.is_empty() && mixers.contains(&Stage::MixFinal));
    for stage in &mixers {
        for b in mixer_bindings(*stage) {
            assert!(bindings.contains(&b), "{b:?}");
        }
    }
    let packed = assemble(&ck, plan(&ck, &spec, PleMode::Disk).unwrap(), bindings).unwrap();
    let (n, k) = (spec.vocab as u64, 256u64);
    assert_eq!(buffer(&packed, HEAD).bytes, n * k * 2, "the head loads as stored");
    assert!(!packed.buffers.iter().any(|b| b.name.starts_with("lm_head.weight.bf12")), "no row or escape table for the head");
    let res = 4 * 256;
    for (module, tensor) in [(MIX0, "input_mix_weight_down.weight"), (MIX0, "block_inject_weight.weight"), (MIXF, "input_mix_weight_down.weight")] {
        let name = format!("{module}.{tensor}");
        assert!(!packed.buffers.iter().any(|b| b.name == name), "{name} is replaced");
        // Rows from the checkpoint's shape; the three buffers at the sizes that shape fixes.
        let rows = ck.tensors[&format!("model.language_model.{name}")].shape[0] as usize;
        assert_eq!(buffer(&packed, &format!("{name}.bf12_table")).bytes, 8 * (rows as u64 + 1), "{name}");
        for (suffix, bytes) in [(".bf12_by_thread", rows * res * 3 / 2), (".bf12_escapes", 4 * (rows * res / 512))] {
            assert_eq!(buffer(&packed, &format!("{name}{suffix}")).bytes, bytes as u64, "{name}{suffix}");
        }
    }
    let staging = packed.staging_bytes(&ck, 1 << 20) as usize;
    let bufs = load(&mut Host, &ck, &packed, staging).unwrap();
    verify(&mut Host, &ck, &packed, &bufs).unwrap();
    assert!(bufs[packed.buffers.iter().position(|b| b.name == HEAD).unwrap()] == tensor(&ck, HEAD));
    // `bf12` refuses the same checkpoint at planning, before any weight is read.
    assert!(sparkforge::plan::build_stored(&spec, &sparkforge::target::GB10, &sparkforge::plan::PlanOpts { prefill_tokens: 64, ctx: 128, verify_rows: vec![] }, Bf16Storage::Bf12).is_err());
}

#[test]
fn flash_next_binds_the_same_weights_under_auto_and_bf12() {
    // `assemble` is a function of the checkpoint's load plan and these bindings, so equal bindings
    // give Flash Next the same buffers and bytes under both storages.
    use sparkforge::plan::Bf16Storage;
    let s = ModelSpec::from_json(&common::raw().to_string(), None).unwrap();
    let (auto, bf12) = (decode_bindings(&s, Bf16Storage::Auto), decode_bindings(&s, Bf16Storage::Bf12));
    assert_eq!(auto, bf12);
    let packed = |b: &[sparkforge::engine::binding::Buffer]| b.iter().filter_map(|b| b.checkpoint_name()).filter(|n| n.contains(".bf12")).collect::<std::collections::BTreeSet<_>>();
    assert!(packed(&auto).contains("lm_head.weight.bf12") && packed(&auto).iter().any(|n| n.ends_with("input_mix_weight_down.weight.bf12_by_thread")));
    assert!(packed(&decode_bindings(&s, Bf16Storage::Checkpoint)).is_empty());
}
