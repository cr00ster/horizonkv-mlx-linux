"""MLA integration tests adapted from Ash Hart's HorizonKV (MIT, see LICENSE)."""

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from hkv_mlx_decode import HorizonMLACache, make_cache, patch_model
from hkv_mlx_decode.mla import HorizonMLAAttention, mla_absorbed_attention


def test_horizon_mla_nvme_parity_needles_and_truncate(tmp_path: Path):
    """Exact fp32 absorbed-MLA parity, cross-block [-1..+4] needle span, O(1) host RAM, truncate()."""
    rng = np.random.default_rng(42)
    H = 4
    d_c = 128
    d_pe = 32
    sink = 16
    hot_window = 64
    B = 16
    scale = (d_c + d_pe) ** -0.5

    # Total 240 tokens -> 16 sinks + 160 cold NVMe tokens (10 full B=16 blocks!) + 64 hot tokens
    T_ctx = 240
    c_np = (rng.standard_normal((T_ctx, d_c)) * 0.35).astype(np.float32)
    pe_np = (rng.standard_normal((T_ctx, d_pe)) * 0.35).astype(np.float32)

    # 1a. Pure exact fp32 parity check when all cold tokens fit inside top_tokens (verifies box + int8 + NVMe round-trip!)
    cache_exact = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_exact",
        box_block_size=B,
        box_top_blocks=32,
        top_tokens=256,
        k_per_query=64,
        refresh_interval=4,
        dtype=mx.bfloat16,
    )
    try:
        # Ingest in chunks to exercise multi-chunk L1_hot -> NVMe L4 spilling
        for s0 in range(0, T_ctx, 48):
            s1 = min(s0 + 48, T_ctx)
            cache_exact.update(mx.array(c_np[s0:s1]), mx.array(pe_np[s0:s1]))

        assert cache_exact.n_tokens() == T_ctx
        assert cache_exact.offset == T_ctx
        assert cache_exact.host_bytes() < 8 * 1024, (
            f"host_bytes too large: {cache_exact.host_bytes()}"
        )
        assert cache_exact.disk_bytes() > 0

        # Single-token query attending over all 240 context + 1 current token
        q_c = mx.array((rng.standard_normal((1, H, 1, d_c)) * 0.5).astype(np.float32))
        q_pe = mx.array((rng.standard_normal((1, H, 1, d_pe)) * 0.5).astype(np.float32))
        c_new = mx.array((rng.standard_normal((1, 1, 1, d_c)) * 0.35).astype(np.float32))
        pe_new = mx.array((rng.standard_normal((1, 1, 1, d_pe)) * 0.35).astype(np.float32))

        out_hkv = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        mx.eval(out_hkv)

        c_all = mx.concatenate([mx.array(c_np), c_new[0, 0]], axis=0)
        pe_all = mx.concatenate([mx.array(pe_np), pe_new[0, 0]], axis=0)
        out_ref = mla_absorbed_attention(q_c, q_pe, c_all, pe_all, scale=scale, mask=None)
        mx.eval(out_ref)

        max_err = float(
            mx.max(mx.abs(out_hkv.astype(mx.float32) - out_ref.astype(mx.float32))).item()
        )
        assert max_err < 2e-2, f"MLA NVMe parity max_err={max_err:.5f} >= 2e-2"

        # Verify shallow truncate (inside L1_hot) and deep truncate (rolling back NVMe L4!)
        cache_exact.truncate(220)
        assert cache_exact.n_tokens() == 220
        assert cache_exact.offset == 220

        disk_before_deep = cache_exact.disk_bytes()
        cache_exact.truncate(100)
        assert cache_exact.n_tokens() == 100
        assert cache_exact.offset == 100
        assert cache_exact.disk_bytes() < disk_before_deep
        assert cache_exact.host_bytes() < 8 * 1024

        # Attend after deep rollback and check parity against first 100 tokens!
        out_after_trunc = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        c_100 = mx.concatenate([mx.array(c_np[:100]), c_new[0, 0]], axis=0)
        pe_100 = mx.concatenate([mx.array(pe_np[:100]), pe_new[0, 0]], axis=0)
        out_ref_100 = mla_absorbed_attention(q_c, q_pe, c_100, pe_100, scale=scale, mask=None)
        mx.eval(out_after_trunc, out_ref_100)
        trunc_err = float(
            mx.max(
                mx.abs(out_after_trunc.astype(mx.float32) - out_ref_100.astype(mx.float32))
            ).item()
        )
        assert trunc_err < 2e-2, f"Post-truncate parity err={trunc_err:.5f}"
    finally:
        cache_exact.close()

    # 1b. Large cold haystack (1,024 tokens) with planted needle RIGHT ON a B=16 block boundary
    #     verifying exact box-bound pruning + cross-block [-1..+4] span expansion!
    T_hay = 1024
    c_hay = (rng.standard_normal((T_hay, d_c)) * 0.25).astype(np.float32)
    pe_hay = (rng.standard_normal((T_hay, d_pe)) * 0.25).astype(np.float32)

    # Cold index = global_pos - sink. Put needle key at cold_idx = 16*5 - 1 = 79 (global pos 95: LAST token of block 4!)
    # and distinct high-signal payload values at global pos 96, 97, 98 (block 5 — next NVMe block!).
    needle_pos = sink + 79  # 95 -> last token of cold block 4
    needle_key_c = np.zeros((d_c,), dtype=np.float32)
    needle_key_c[:16] = 2.5
    needle_key_pe = np.zeros((d_pe,), dtype=np.float32)
    needle_key_pe[:8] = 2.5
    c_hay[needle_pos] = needle_key_c
    pe_hay[needle_pos] = needle_key_pe

    # Plant neighbor value signature across the block boundary (global pos 96, 97, 98 = start of block 5!)
    span_sig = np.zeros((d_c,), dtype=np.float32)
    span_sig[32:48] = 3.0
    for off in (1, 2, 3):
        c_hay[needle_pos + off] = 0.2 * needle_key_c + span_sig

    cache_needle = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_needle",
        box_block_size=B,
        box_top_blocks=4,  # aggressively prune >90% of cold NVMe blocks!
        top_tokens=8,
        k_per_query=4,
        expand_lo=-1,
        expand_hi=4,
        dtype=mx.bfloat16,
    )
    try:
        for s0 in range(0, T_hay, 128):
            cache_needle.update(mx.array(c_hay[s0 : s0 + 128]), mx.array(pe_hay[s0 : s0 + 128]))

        assert cache_needle.host_bytes() < 8 * 1024
        assert cache_needle.disk_bytes() > 0

        # Head 0 queries the needle key; Head 1 queries the cross-block span payload!
        q_c_n = np.zeros((1, H, 1, d_c), dtype=np.float32)
        q_pe_n = np.zeros((1, H, 1, d_pe), dtype=np.float32)
        q_c_n[0, 0, 0] = needle_key_c * 2.0
        q_pe_n[0, 0, 0] = needle_key_pe * 2.0
        # Head 1 weakly aligns with needle key + strongly with span payload (in NEXT block!)
        q_c_n[0, 1, 0] = span_sig * 2.0

        # Query cold store directly to verify cross-block [-1..+4] pulled BOTH needle_pos and needle_pos+1..3!
        paged_c, paged_pe = cache_needle.query_cold(
            mx.array(q_c_n[0, :1, :, :]), mx.array(q_pe_n[0, :1, :, :])
        )
        mx.eval(paged_c, paged_pe)
        paged_c_np = np.array(paged_c.astype(mx.float32))
        # Cosine / dot match against both needle_key_c and neighbor span_sig must be high!
        max_needle_sim = float((paged_c_np @ needle_key_c).max())
        max_span_sim = float((paged_c_np @ span_sig).max())
        assert max_needle_sim > 90.0, (
            f"Failed to retrieve planted needle (sim={max_needle_sim:.2f})"
        )
        assert max_span_sim > 120.0, (
            f"Failed cross-block [-1..+4] span expansion (sim={max_span_sim:.2f})"
        )

        # Full update_and_attend parity on the sharp needle head vs exact fp32 over all 1,025 tokens
        c_q = mx.zeros((1, 1, 1, d_c), dtype=mx.float32)
        pe_q = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)
        out_n = cache_needle.update_and_attend(
            mx.array(q_c_n), mx.array(q_pe_n), c_q, pe_q, scale=scale
        )
        out_n_ref = mla_absorbed_attention(
            mx.array(q_c_n),
            mx.array(q_pe_n),
            mx.concatenate([mx.array(c_hay), c_q[0, 0]], axis=0),
            mx.concatenate([mx.array(pe_hay), pe_q[0, 0]], axis=0),
            scale=scale,
        )
        mx.eval(out_n, out_n_ref)
        head0_err = float(
            mx.max(
                mx.abs(out_n[0, 0].astype(mx.float32) - out_n_ref[0, 0].astype(mx.float32))
            ).item()
        )
        assert head0_err < 2e-2, f"Needle retrieval head0_err={head0_err:.5f}"
    finally:
        cache_needle.close()


def test_horizon_mla_ram_mode_and_v2_attention_wrapper(tmp_path: Path):
    """Test HorizonMLACache RAM mode + HorizonMLAAttention on synthetic DeepSeek-V2 (incl. 4-bit kv_b_proj)."""

    class TinyDSV2Attention(nn.Module):
        def __init__(
            self,
            hidden: int = 64,
            num_heads: int = 4,
            d_c: int = 32,
            d_nope: int = 16,
            d_pe: int = 16,
            d_v: int = 16,
        ):
            super().__init__()
            self.num_heads = num_heads
            self.q_lora_rank = None
            self.kv_lora_rank = d_c
            self.qk_nope_head_dim = d_nope
            self.qk_rope_head_dim = d_pe
            self.v_head_dim = d_v
            self.q_head_dim = d_nope + d_pe
            self.scale = self.q_head_dim**-0.5
            self.q_proj = nn.Linear(hidden, num_heads * self.q_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(hidden, d_c + d_pe, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(d_c)
            self.kv_b_proj = nn.Linear(d_c, num_heads * (d_nope + d_v), bias=False)
            self.o_proj = nn.Linear(num_heads * d_v, hidden, bias=False)
            self.rope = nn.RoPE(d_pe, traditional=True)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_proj(x).reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
            q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
            ckv = self.kv_a_proj_with_mqa(x)
            ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
            kv = (
                self.kv_b_proj(self.kv_a_layernorm(ckv))
                .reshape(B, L, self.num_heads, -1)
                .transpose(0, 2, 1, 3)
            )
            k_nope, values = mx.split(kv, [self.qk_nope_head_dim], axis=-1)
            q_pe = self.rope(q_pe)
            k_pe = mx.repeat(self.rope(k_pe), self.num_heads, axis=1)
            out = mx.fast.scaled_dot_product_attention(
                mx.concatenate([q_nope, q_pe], axis=-1),
                mx.concatenate([k_nope, k_pe], axis=-1),
                values,
                scale=self.scale,
                mask="causal" if L > 1 else None,
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class TinyDSV2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TinyDSV2Attention()

        def __call__(self, x, mask=None, cache=None):
            return x + self.self_attn(x, mask=mask, cache=cache)

    class TinyDSV2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TinyDSV2Layer(), TinyDSV2Layer()]

        def __call__(self, x, cache=None):
            if cache is None:
                cache = [None] * len(self.layers)
            for layer, c in zip(self.layers, cache):
                x = layer(x, mask=c.make_mask(x.shape[1]) if c is not None else "causal", cache=c)
            return x

    model = TinyDSV2Model()
    # Quantize kv_b_proj to 4-bit to mirror DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx!
    nn.quantize(model, group_size=32, bits=4, class_predicate=lambda p, m: p.endswith("kv_b_proj"))
    mx.eval(model.parameters())

    assert patch_model(model) == 2
    assert isinstance(model.layers[0].self_attn, HorizonMLAAttention)
    caches = make_cache(model, disk_dir=tmp_path / "mla_v2", hot_window=32, refresh_interval=4)
    try:
        x_pre = mx.random.normal((1, 80, 64)).astype(mx.bfloat16)
        y_pre = model(x_pre, cache=caches)
        mx.eval(y_pre, [c.state for c in caches])
        assert y_pre.shape == (1, 80, 64)
        assert caches[0].offset == 80

        # Exercise the quantized single-token path with a cold lookup.
        x_dec = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        y_dec = model(x_dec, cache=caches)
        mx.eval(y_dec)
        assert y_dec.shape == (1, 1, 64)
        assert caches[0].offset == 81

        assert len(caches) == 2
        assert all(c.disk_bytes() > 0 for c in caches)
        assert all(c.host_bytes() == 0 for c in caches)
    finally:
        for cache in caches:
            cache.close()

    # Also verify RAM mode (disk_path=None)
    ram_cache = HorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16, disk_path=None
    )
    ram_cache.update(mx.random.normal((40, 32)), mx.random.normal((40, 16)))
    assert ram_cache.disk_bytes() == 0
    assert ram_cache.host_bytes() > 0
    ram_cache.close()
