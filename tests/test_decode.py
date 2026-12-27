"""Single-token MLA regression tests. No downloaded weights required."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from hkv_mlx_decode.mla import (
    HorizonMLACache,
    _v2_decode,
    load_mla_session,
    save_mla_session,
)


@pytest.mark.parametrize("quantized", [False, True])
def test_v2_absorbed_decode_matches_expanded(quantized):
    mx.random.seed(5)
    heads, rank, rope, nope, value = 4, 128, 32, 64, 32
    proj = nn.Linear(rank, heads * (nope + value), bias=False)
    proj.set_dtype(mx.float16)
    if quantized:
        proj = nn.QuantizedLinear.from_linear(proj, group_size=64, bits=4)
    scale = (nope + rope) ** -0.5
    attn = SimpleNamespace(kv_b_proj=proj, v_head_dim=value, kv_lora_rank=rank, scale=scale)
    cache = HorizonMLACache(rank, rope, sink=2, hot_window=32)
    c = mx.random.normal((30, rank)).astype(mx.bfloat16)
    pe = mx.random.normal((30, rope)).astype(mx.bfloat16)
    cache.update(c[:-1], pe[:-1])
    q = mx.random.normal((1, heads, 1, nope)).astype(mx.float16)
    qp = mx.random.normal((1, heads, 1, rope)).astype(mx.float16)
    got = _v2_decode(attn, cache, q, qp, c[-1:], pe[-1:])
    kv = proj(c.astype(q.dtype)).reshape(30, heads, -1).transpose(1, 0, 2)
    k, v = mx.split(kv, [nope], axis=-1)
    scores = (q[0] @ k.swapaxes(-1, -2) + qp[0] @ pe.astype(q.dtype).T) * scale
    expected = mx.softmax(scores, axis=-1, precise=True) @ v
    np.testing.assert_allclose(np.asarray(got[0]), np.asarray(expected), atol=2e-3, rtol=1e-2)


def test_decode_ring_rollover_trim_and_resume(tmp_path):
    # Deliberately use an unaligned window so a spill straddles the ring end.
    cache = HorizonMLACache(
        32, 8, sink=3, hot_window=13, box_block_size=4, disk_path=tmp_path / "ring"
    )
    data = mx.broadcast_to(mx.arange(128)[:, None], (128, 32)).astype(mx.bfloat16)

    def append(n):
        start = cache.offset
        x = data[start : start + n]
        cache.update(x, x[:, :8])
        assert cache.offset == start + n
        assert cache.host_bytes() == 0
        assert cache._n_cold % 4 == 0
        assert cache._n_cold == max(cache.hot_start - cache.sink, 0)
        assert cache.offset - cache.hot_start <= 16
        pos = np.arange(cache.hot_start, cache.offset)
        np.testing.assert_array_equal(np.asarray(cache.hot_pos), pos)
        for buf in (cache.hot_c, cache.hot_pe):
            np.testing.assert_array_equal(np.asarray(buf[:, 0].astype(mx.float32)), pos)

    try:
        for _ in range(48):
            append(1)
        cache.trim(3)
        append(9)
        for _ in range(17):
            append(1)
        session = save_mla_session([cache], tmp_path / "saved")
        cache.close()
        (cache,) = load_mla_session(session)
        for _ in range(23):
            append(1)
        rows = cache._read_blocks_disk(np.arange(cache._n_blocks, dtype=np.int32))
        np.testing.assert_array_equal(rows["pos"].ravel(), np.arange(3, cache.hot_start))
        for field, scale in [("c", "cs"), ("pe", "ps")]:
            restored = rows[field][:, :, 0] * rows[scale].astype(np.float32)
            np.testing.assert_allclose(restored, rows["pos"], atol=0.05)
    finally:
        cache.close()


def test_decode_budget_includes_ring_and_reused_pages(tmp_path):
    cache = HorizonMLACache(disk_path=tmp_path / "budget", top_tokens=512)
    try:
        c = mx.random.normal((1536, 512)).astype(mx.bfloat16)
        pe = mx.random.normal((1536, 64)).astype(mx.bfloat16)
        cache.update(c, pe)
        assert cache.gpu_kv_bytes() * 27 == 16478208
        for n in [7] + [1] * 33:
            qa = mx.random.normal((1, 16, n, 512))
            qp = mx.random.normal((1, 16, n, 64))
            mx.eval(cache.fetch_active_latents(qa, qp, c[:n], pe[:n]))
            cache.update(c[:n], pe[:n])
            assert cache.host_bytes() == 0
            assert sum(x.nbytes for x in cache.state) <= cache.gpu_kv_bytes()
            assert cache.gpu_kv_bytes() * 27 <= 25 * 1024**2
    finally:
        cache.close()


def test_l4_refresh_is_independent_of_spill_cadence(tmp_path, monkeypatch):
    cache = HorizonMLACache(
        64,
        16,
        sink=2,
        hot_window=16,
        box_block_size=4,
        refresh_interval=8,
        disk_path=tmp_path / "cadence",
    )
    calls = []
    original = cache.query_cold

    def record(*args, **kwargs):
        calls.append(cache.offset)
        return original(*args, **kwargs)

    monkeypatch.setattr(cache, "query_cold", record)
    try:
        c, pe = mx.ones((30, 64)), mx.ones((30, 16))
        cache.update(c, pe)
        for _ in range(17):
            cache.fetch_active_latents(c[None, None, :1], pe[None, None, :1], c[:1], pe[:1])
            cache.update(c[:1], pe[:1])
            assert cache._tail_c is None and cache._tail_pe is None and cache.host_bytes() == 0
        assert calls == [30, 38, 46]
    finally:
        cache.close()


def test_partial_nvme_tail_is_released_when_completed(tmp_path):
    cache = HorizonMLACache(
        64, 16, sink=0, hot_window=4, box_block_size=4, disk_path=tmp_path / "tail"
    )
    try:
        c, pe = mx.ones((12, 64)), mx.ones((12, 16))
        cache.update(c, pe)
        cache._truncate_cold(6)
        assert cache.host_bytes() == 2 * (64 + 16 + 8)
        assert cache._tail_c.shape == (2, 64)
        assert cache._tail_pe.shape == (2, 16)
        cache._append_cold(c[:2], pe[:2], mx.arange(6, 8))
        assert cache.host_bytes() == 0 and cache._tail_c is None
    finally:
        cache.close()


@pytest.mark.parametrize("suffix", ["blk", "box"])
def test_create_cache_preserves_existing_files(tmp_path, suffix):
    existing = tmp_path / f"prefix.mla.{suffix}"
    existing.write_bytes(b"saved")
    with pytest.raises(FileExistsError):
        HorizonMLACache(disk_path=tmp_path / "prefix")
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"saved"


def test_close_is_idempotent_after_path_is_reused(tmp_path):
    prefix = tmp_path / "prefix"
    first = HorizonMLACache(disk_path=prefix)
    first.close()
    second = HorizonMLACache(disk_path=prefix)
    try:
        first.close()
        for suffix in ("blk", "box"):
            assert (tmp_path / f"prefix.mla.{suffix}").is_file()
    finally:
        second.close()


def test_invalid_metadata_rejected_before_reopen(tmp_path):
    import json

    cache = HorizonMLACache(disk_path=tmp_path / "blocks")
    try:
        session = save_mla_session([cache], tmp_path / "snapshot")
    finally:
        cache.close()
    manifest = session / "meta.json"
    meta = json.loads(manifest.read_text())
    del meta["layers"][0]["box_top_blocks"]
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata for layer 0"):
        load_mla_session(session)


@pytest.mark.parametrize("damage", ["missing", "truncated", "symlink"])
def test_reopen_failure_closes_all_layers(tmp_path, monkeypatch, damage):
    import os

    caches = [
        HorizonMLACache(32, 8, hot_window=8, sink=0, disk_path=tmp_path / str(i)) for i in range(2)
    ]
    try:
        for c in caches:
            c.update(mx.ones((40, 32)), mx.ones((40, 8)))
        session = save_mla_session(caches, tmp_path / "snapshot")
    finally:
        for c in caches:
            c.close()

    index = tmp_path / "1.mla.box"
    index.unlink()
    if damage == "truncated":
        index.touch()
    elif damage == "symlink":
        index.symlink_to(tmp_path / "0.mla.box")

    opened = []
    real_open = os.open

    def track(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if str(path).endswith((".mla.blk", ".mla.box")):
            opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track)
    error = ValueError if damage == "truncated" else OSError
    with pytest.raises(error) as caught:
        load_mla_session(session)
    # Keep the traceback alive to distinguish cleanup from garbage collection.
    assert caught.value is not None and len(opened) >= 3
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert (tmp_path / "0.mla.box").is_file()
