"""Disk-backed multi-head latent attention for MLX.

Adapted from HorizonKV by Ash Hart (MIT). See LICENSE and ATTRIBUTION.md.
The optimized path targets batch-one, bias-free DeepSeek-V2 decode. Cold
retrieval is approximate. The cache counters measure retained payload only.
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import math
import os
import resource
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_NOFILE_BUMPED = False
_NVME_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        _NVME_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    return _NVME_POOL


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    with suppress(OSError, ValueError):
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    with suppress(OSError):
        fcntl.fcntl(fd, _F_NOCACHE, 1)


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n


def _pread_all(fd: int, size: int, offset: int) -> bytes:
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    got = 0
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
        chunks.append(chunk)
        got += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _quant_int8_rows(x: mx.array) -> tuple[mx.array, mx.array]:
    """Per-token symmetric int8 quantization on GPU: (M, D) -> (int8 (M, D), fp16 (M,))."""
    xf = x.astype(mx.float32)
    amax = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-6)
    scale = (amax / 127.0).astype(mx.float16)
    q = mx.clip(mx.round(xf / scale.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
    return q, scale.reshape(-1)


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale s >= amax / 127.0 so 127 * float32(s) >= amax (exact upper bound)."""
    raw = (np.maximum(amax, 1e-6) / 127.0).astype(np.float16)
    under = (raw.astype(np.float32) * 127.0) < amax
    if np.any(under):
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def mla_absorbed_attention(
    q_nope_abs: mx.array,
    q_pe: mx.array,
    c_kv: mx.array,
    k_pe: mx.array,
    scale: float,
    mask: Any | None = None,
) -> mx.array:
    """Exact absorbed-space MLA attention: softmax((q_nope_abs @ c_KV^T + q_pe @ k_pe^T) * scale) @ c_KV.

    Accepts either 4D `(B, H, L, d_c)` / `(B, H, L, d_pe)` or 3D `(H, L, d_c)` / `(H, L, d_pe)`
    queries, paired with `c_kv` of shape `(B, 1, T, d_c)`, `(B, T, d_c)`, `(1, T, d_c)`, or `(T, d_c)`
    (and matching `k_pe`). Computations run in float32 for the reference path and cast output back to
    `q_nope_abs.dtype`.
    """
    orig_dtype = q_nope_abs.dtype
    squeeze_batch = False
    if q_nope_abs.ndim == 3:
        squeeze_batch = True
        q_c = q_nope_abs[None]
        q_p = q_pe[None]
    else:
        q_c = q_nope_abs
        q_p = q_pe

    B, H, L, d_c = q_c.shape

    if c_kv.ndim == 2:
        c_4 = c_kv[None, None, :, :]
        p_4 = k_pe[None, None, :, :]
    elif c_kv.ndim == 3:
        c_4 = c_kv[:, None, :, :] if c_kv.shape[0] == B else c_kv[None, :, :, :]
        p_4 = k_pe[:, None, :, :] if k_pe.shape[0] == B else k_pe[None, :, :, :]
    else:
        c_4 = c_kv
        p_4 = k_pe

    T = int(c_4.shape[-2])
    if T == 0:
        out = mx.zeros((B, H, L, d_c), dtype=orig_dtype)
        return out[0] if squeeze_batch else out

    qc_f = q_c.astype(mx.float32)
    qp_f = q_p.astype(mx.float32)
    cf = c_4.astype(mx.float32)
    pf = p_4.astype(mx.float32)

    scores = (mx.matmul(qc_f, cf.swapaxes(-1, -2)) + mx.matmul(qp_f, pf.swapaxes(-1, -2))) * float(
        scale
    )

    if mask is not None:
        if isinstance(mask, str):
            if mask == "causal":
                q_idx = mx.arange(T - L, T, dtype=mx.int32)[:, None]
                k_idx = mx.arange(T, dtype=mx.int32)[None, :]
                scores = mx.where(q_idx >= k_idx, scores, mx.array(-1e9, dtype=mx.float32))
            else:
                raise ValueError(f"Unsupported string mask: {mask!r}")
        elif isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.array(-1e9, dtype=mx.float32))
            else:
                scores = scores + mask.astype(mx.float32)

    probs = mx.softmax(scores, axis=-1, precise=True)
    out = mx.matmul(probs, cf).astype(orig_dtype)
    return out[0] if squeeze_batch else out


class HorizonMLACache:
    """Cache compressed latents for one MLA layer.

    Sinks and recent rows stay in MLX arrays. With a disk path, older rows
    live in indexed int8 blocks. Without a disk path the archive grows in RAM.
    """

    def __init__(
        self,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        *,
        sink: int = 16,
        hot_window: int = 512,
        disk_path: Path | None = None,
        box_block_size: int = 16,
        box_top_blocks: int = 96,
        top_tokens: int = 384,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_l4_tokens: int = 2048,
        refresh_interval: int = 16,
        dtype: mx.Dtype = mx.bfloat16,
        unlink_on_close: bool = True,
    ):
        self.d_c = int(kv_lora_rank)
        self.d_pe = int(qk_rope_head_dim)
        self.sink = int(sink)
        self.hot_window = int(hot_window)
        self.box_block_size = max(1, int(box_block_size))
        self.box_top_blocks = int(box_top_blocks)
        self.top_tokens = int(top_tokens)
        self.k_per_query = int(k_per_query)
        self.expand_lo = int(expand_lo)
        self.expand_hi = int(expand_hi)
        self.max_l4_tokens = max(64, int(max_l4_tokens))
        self.refresh_interval = max(1, int(refresh_interval))
        self.dtype = dtype
        self.disk_path = Path(disk_path).absolute() if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)

        self.offset: int = 0
        self.n_sink: int = 0
        self.hot_start: int = 0

        # Persistent GPU state: L0 sinks + L1_hot ring
        self.sink_c = mx.zeros((self.sink, self.d_c), dtype=self.dtype)
        self.sink_pe = mx.zeros((self.sink, self.d_pe), dtype=self.dtype)
        self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
        self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
        self.hot_pos = mx.zeros((0,), dtype=mx.int32)

        # Bound retained decode pages to 288 KiB per layer (256 BF16 V2 rows).
        # Multi-token queries can still use the full transient retrieval budget.
        row_bytes = (self.d_c + self.d_pe) * self.sink_c.itemsize
        self._decode_rows = min(self.max_l4_tokens, max(1, (288 * 1024) // row_bytes))
        self._dec_c: mx.array | None = None
        self._dec_pe: mx.array | None = None
        self._dec_age: int = 0

        # Cold L4 packed block + exact min-max bounding box dtypes
        B, dc, dpe = self.box_block_size, self.d_c, self.d_pe
        self._tok_bytes: int = dc + dpe + 8  # int8 c + int8 pe + fp16 cs + fp16 ps + i32 pos
        self._blk_dtype = np.dtype(
            [
                ("c", np.int8, (B, dc)),
                ("pe", np.int8, (B, dpe)),
                ("cs", np.float16, (B,)),
                ("ps", np.float16, (B,)),
                ("pos", np.int32, (B,)),
            ],
            align=False,
        )
        # Exact [floor(min), ceil(max)] bounding box over [c_KV, k_pe] with separate scales
        self._box_dtype = np.dtype(
            [
                ("c_min", np.int8, (dc,)),
                ("c_max", np.int8, (dc,)),
                ("pe_min", np.int8, (dpe,)),
                ("pe_max", np.int8, (dpe,)),
                ("c_scale", np.float16),
                ("pe_scale", np.float16),
            ],
            align=False,
        )
        self._blk_bytes: int = int(self._blk_dtype.itemsize)
        self._box_bytes: int = int(self._box_dtype.itemsize)

        # RAM-mode cold archive buffers (used only when disk_path is None)
        self._ram_cap: int = 0
        self._ram_c: np.ndarray | None = None
        self._ram_pe: np.ndarray | None = None
        self._ram_cs: np.ndarray | None = None
        self._ram_ps: np.ndarray | None = None
        self._ram_pos: np.ndarray | None = None

        # Disk archive state
        self._n_cold: int = 0
        self._n_blocks: int = 0
        self._tail_n: int = 0
        self._blk_fd: int = -1
        self._box_fd: int = -1
        self._blk_file: Path | None = None
        self._box_file: Path | None = None
        self._owns_fds: bool = True

        self._tail_c: np.ndarray | None = None
        self._tail_pe: np.ndarray | None = None
        self._tail_cs: np.ndarray | None = None
        self._tail_ps: np.ndarray | None = None
        self._tail_pos: np.ndarray | None = None

        if self.disk_path is not None:
            self._open_disk_files(self.disk_path)

    def _open_disk_files(self, path: Path) -> None:
        _ensure_nofile(4096)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Session metadata points at these files. Never truncate a saved session
        # or unlink an existing file if creating the second file fails.
        blk = Path(f"{path}.mla.blk")
        box = Path(f"{path}.mla.box")
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        self._blk_fd = os.open(blk, flags, 0o600)
        try:
            self._box_fd = os.open(box, flags, 0o600)
        except OSError:
            os.close(self._blk_fd)
            self._blk_fd = -1
            blk.unlink(missing_ok=True)
            raise
        self._blk_file, self._box_file = blk, box
        _enable_nocache(self._blk_fd)
        _enable_nocache(self._box_fd)
        self._owns_fds = True

    def _set_tail(self, n: int, *arrays: np.ndarray) -> None:
        """Own only a partial legacy/rollback block. Aligned spills keep no CPU KV."""
        if n:
            self._tail_c, self._tail_pe, self._tail_cs, self._tail_ps, self._tail_pos = (
                a[:n].copy() for a in arrays
            )
        else:
            self._tail_c = self._tail_pe = self._tail_cs = self._tail_ps = self._tail_pos = None
        self._tail_n = n

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    def close(self) -> None:
        if not getattr(self, "_owns_fds", False):
            return
        self._owns_fds = False
        for attr in ("_blk_fd", "_box_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
                setattr(self, attr, -1)
        if self._unlink_on_close:
            for p in (self._blk_file, self._box_file):
                if p is not None:
                    with suppress(OSError):
                        p.unlink(missing_ok=True)

    def __del__(self) -> None:
        self.close()

    def __deepcopy__(self, memo: dict[int, Any]) -> HorizonMLACache:
        """Safe deep copy for mlx_lm LRUPromptCache without double-closing NVMe fds."""
        new_dp: Path | None = None
        if self.disk_path is not None:
            new_dp = self.disk_path.parent / f"{self.disk_path.name}_fork_{uuid.uuid4().hex[:8]}"
        clone = HorizonMLACache(
            kv_lora_rank=self.d_c,
            qk_rope_head_dim=self.d_pe,
            sink=self.sink,
            hot_window=self.hot_window,
            disk_path=new_dp,
            box_block_size=self.box_block_size,
            box_top_blocks=self.box_top_blocks,
            top_tokens=self.top_tokens,
            k_per_query=self.k_per_query,
            expand_lo=self.expand_lo,
            expand_hi=self.expand_hi,
            max_l4_tokens=self.max_l4_tokens,
            refresh_interval=self.refresh_interval,
            dtype=self.dtype,
            unlink_on_close=self._unlink_on_close,
        )
        memo[id(self)] = clone
        clone.offset = self.offset
        clone.n_sink = self.n_sink
        clone.hot_start = self.hot_start
        clone.sink_c = mx.contiguous(self.sink_c)
        clone.sink_pe = mx.contiguous(self.sink_pe)
        clone.hot_c = mx.contiguous(self.hot_c)
        clone.hot_pe = mx.contiguous(self.hot_pe)
        clone.hot_pos = mx.contiguous(self.hot_pos)
        clone._n_cold = self._n_cold
        clone._n_blocks = self._n_blocks
        clone._tail_n = self._tail_n

        if self.is_disk:
            if self._n_blocks > 0:
                raw_blk = _pread_all(self._blk_fd, self._n_blocks * self._blk_bytes, 0)
                raw_box = _pread_all(self._box_fd, self._n_blocks * self._box_bytes, 0)
                _pwrite_all(clone._blk_fd, raw_blk, 0)
                _pwrite_all(clone._box_fd, raw_box, 0)
            if self._tail_n > 0:
                clone._set_tail(
                    self._tail_n,
                    self._tail_c,
                    self._tail_pe,
                    self._tail_cs,
                    self._tail_ps,
                    self._tail_pos,
                )
        elif self._n_cold > 0:
            clone._ensure_ram_cap(self._n_cold)
            n = self._n_cold
            clone._ram_c[:n] = self._ram_c[:n]
            clone._ram_pe[:n] = self._ram_pe[:n]
            clone._ram_cs[:n] = self._ram_cs[:n]
            clone._ram_ps[:n] = self._ram_ps[:n]
            clone._ram_pos[:n] = self._ram_pos[:n]
        return clone

    def _hot_parts(self, buf: mx.array) -> tuple[mx.array, ...]:
        """Chronological views of a packed prompt or the decode ring."""
        n = self.hot_pos.shape[0]
        if n == buf.shape[0] and self._head == 0:
            return (buf,)
        end = self._head + n
        if end <= buf.shape[0]:
            return (buf[self._head : end],)
        return (buf[self._head :], buf[: end - buf.shape[0]])

    def _ordered(self, buf: mx.array) -> mx.array:
        parts = self._hot_parts(buf)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    # Snapshots, rollback, and the v1 on-disk format all use chronological rows.
    @property
    def hot_c(self) -> mx.array:
        return self._ordered(self._hot_c)

    @hot_c.setter
    def hot_c(self, value: mx.array) -> None:
        self._hot_c = value
        self._head = 0

    @property
    def hot_pe(self) -> mx.array:
        return self._ordered(self._hot_pe)

    @hot_pe.setter
    def hot_pe(self, value: mx.array) -> None:
        self._hot_pe = value
        self._head = 0

    # --- Standard mlx_lm cache protocol ---

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> str | None:
        if N == 1:
            return None
        return "causal"

    @property
    def state(self) -> list[mx.array]:
        out = [self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos]
        if self._dec_c is not None and self._dec_pe is not None:
            out.extend([self._dec_c, self._dec_pe])
        return out

    @state.setter
    def state(self, v: Any) -> None:
        if not v:
            return
        self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos = v[:5]
        self._dec_c, self._dec_pe = v[5:7] if len(v) >= 7 else (None, None)
        self._dec_age = 0

    def size(self) -> int:
        return int(self.offset)

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        if n > 0:
            self.truncate(self.offset - n)
        return n

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes()

    # --- Telemetry API ---

    def n_tokens(self) -> int:
        return int(self.offset)

    def n_cold_tokens(self) -> int:
        return int(self._n_cold)

    def gpu_kv_bytes(self) -> int:
        """Retained KV, including unused ring capacity and cached L4 pages."""
        return sum(
            x.nbytes
            for x in (
                self.sink_c,
                self.sink_pe,
                self._hot_c,
                self._hot_pe,
                self.hot_pos,
                self._dec_c,
                self._dec_pe,
            )
            if x is not None
        )

    def host_bytes(self) -> int:
        """Permanent host KV bytes. Aligned NVMe sessions have no resident tail."""
        if self.is_disk:
            return int(self._tail_n * self._tok_bytes)
        return int(self._n_cold * self._tok_bytes)

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        return int(self._n_blocks * (self._blk_bytes + self._box_bytes))

    # --- Cold L4 storage internals ---

    def _ensure_ram_cap(self, need: int) -> None:
        if need <= self._ram_cap:
            return
        nc = max(512, self._ram_cap * 2)
        while nc < need:
            nc *= 2
        rc = np.empty((nc, self.d_c), dtype=np.int8)
        rpe = np.empty((nc, self.d_pe), dtype=np.int8)
        rcs = np.empty((nc,), dtype=np.float16)
        rps = np.empty((nc,), dtype=np.float16)
        rpos = np.full((nc,), -1, dtype=np.int32)
        if self._n_cold > 0:
            n = self._n_cold
            rc[:n] = self._ram_c[:n]
            rpe[:n] = self._ram_pe[:n]
            rcs[:n] = self._ram_cs[:n]
            rps[:n] = self._ram_ps[:n]
            rpos[:n] = self._ram_pos[:n]
        self._ram_c, self._ram_pe = rc, rpe
        self._ram_cs, self._ram_ps = rcs, rps
        self._ram_pos = rpos
        self._ram_cap = nc

    def _write_blocks_disk(
        self,
        c_b: np.ndarray,  # (nb, B, d_c) int8
        pe_b: np.ndarray,  # (nb, B, d_pe) int8
        cs_b: np.ndarray,  # (nb, B) float16
        ps_b: np.ndarray,  # (nb, B) float16
        pos_b: np.ndarray,  # (nb, B) int32
    ) -> None:
        nb = int(c_b.shape[0])
        if nb == 0:
            return
        blks = np.empty((nb,), dtype=self._blk_dtype)
        blks["c"] = c_b
        blks["pe"] = pe_b
        blks["cs"] = cs_b
        blks["ps"] = ps_b
        blks["pos"] = pos_b

        # Exact [floor(min), ceil(max)] bounding boxes over c_KV and k_pe
        xc = c_b.astype(np.float32) * cs_b.astype(np.float32)[:, :, None]  # (nb, B, d_c)
        xpe = pe_b.astype(np.float32) * ps_b.astype(np.float32)[:, :, None]  # (nb, B, d_pe)

        c_min_f = xc.min(axis=1)
        c_max_f = xc.max(axis=1)
        c_amax = np.maximum(np.abs(c_min_f), np.abs(c_max_f)).max(axis=1)
        c_scale = _fp16_scale_ceil(c_amax)
        c_inv = 1.0 / np.maximum(c_scale.astype(np.float32)[:, None], 1e-8)
        c_min_q = np.clip(np.floor(c_min_f * c_inv), -127.0, 127.0).astype(np.int8)
        c_max_q = np.clip(np.ceil(c_max_f * c_inv), -127.0, 127.0).astype(np.int8)

        pe_min_f = xpe.min(axis=1)
        pe_max_f = xpe.max(axis=1)
        pe_amax = np.maximum(np.abs(pe_min_f), np.abs(pe_max_f)).max(axis=1)
        pe_scale = _fp16_scale_ceil(pe_amax)
        pe_inv = 1.0 / np.maximum(pe_scale.astype(np.float32)[:, None], 1e-8)
        pe_min_q = np.clip(np.floor(pe_min_f * pe_inv), -127.0, 127.0).astype(np.int8)
        pe_max_q = np.clip(np.ceil(pe_max_f * pe_inv), -127.0, 127.0).astype(np.int8)

        boxes = np.empty((nb,), dtype=self._box_dtype)
        boxes["c_min"] = c_min_q
        boxes["c_max"] = c_max_q
        boxes["pe_min"] = pe_min_q
        boxes["pe_max"] = pe_max_q
        boxes["c_scale"] = c_scale
        boxes["pe_scale"] = pe_scale

        _pwrite_all(self._blk_fd, blks.tobytes(), self._n_blocks * self._blk_bytes)
        _pwrite_all(self._box_fd, boxes.tobytes(), self._n_blocks * self._box_bytes)
        self._n_blocks += nb

    def _read_blocks_disk(self, blk_ids: np.ndarray) -> np.ndarray:
        """Coalesced (and QD=16 parallel for scattered runs) NVMe pread for sorted unique block IDs."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_dtype)
        if int(blk_ids[-1]) - int(blk_ids[0]) + 1 == nb:
            raw = _pread_all(self._blk_fd, nb * self._blk_bytes, int(blk_ids[0]) * self._blk_bytes)
            return np.frombuffer(raw, dtype=self._blk_dtype)
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, nb):
            if int(blk_ids[i]) != int(blk_ids[i - 1]) + 1:
                runs.append((s0, i, int(blk_ids[s0]), int(blk_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, nb, int(blk_ids[s0]), int(blk_ids[nb - 1]) + 1))

        bsz = self._blk_bytes
        fd = self._blk_fd
        if len(runs) <= 4:
            out = np.empty((nb,), dtype=self._blk_dtype)
            for os0, os1, bl, bh in runs:
                cnt = bh - bl
                raw = _pread_all(fd, cnt * bsz, bl * bsz)
                out[os0:os1] = np.frombuffer(raw, dtype=self._blk_dtype, count=cnt)
            return out

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int]]) -> bytes:
            return b"".join(_pread_all(fd, (bh - bl) * bsz, bl * bsz) for _, _, bl, bh in sub_runs)

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        raw_all = b"".join(f.result() for f in futs)
        return np.frombuffer(raw_all, dtype=self._blk_dtype, count=nb)

    def _append_cold(
        self,
        c_mx: mx.array,  # (M, d_c)
        pe_mx: mx.array,  # (M, d_pe)
        pos_mx: mx.array,  # (M,) int32
    ) -> None:
        m = int(c_mx.shape[0])
        if m == 0:
            return
        c, cs = _quant_int8_rows(c_mx)
        pe, ps = _quant_int8_rows(pe_mx)
        # A full spill crosses the device boundary once for both latents.
        mx.eval(c, cs, pe, ps, pos_mx)
        c_i8, cs_f16 = np.asarray(c), np.asarray(cs)
        pe_i8, ps_f16 = np.asarray(pe), np.asarray(ps)
        pos_i32 = np.asarray(pos_mx, dtype=np.int32).reshape(-1)

        if not self.is_disk:
            self._ensure_ram_cap(self._n_cold + m)
            s0, s1 = self._n_cold, self._n_cold + m
            self._ram_c[s0:s1] = c_i8
            self._ram_pe[s0:s1] = pe_i8
            self._ram_cs[s0:s1] = cs_f16
            self._ram_ps[s0:s1] = ps_f16
            self._ram_pos[s0:s1] = pos_i32
            self._n_cold = s1
            return

        B = self.box_block_size
        if self._tail_n > 0:
            tn = self._tail_n
            c_all = np.concatenate([self._tail_c[:tn], c_i8], axis=0)
            pe_all = np.concatenate([self._tail_pe[:tn], pe_i8], axis=0)
            cs_all = np.concatenate([self._tail_cs[:tn], cs_f16], axis=0)
            ps_all = np.concatenate([self._tail_ps[:tn], ps_f16], axis=0)
            pos_all = np.concatenate([self._tail_pos[:tn], pos_i32], axis=0)
        else:
            c_all, pe_all, cs_all, ps_all, pos_all = c_i8, pe_i8, cs_f16, ps_f16, pos_i32

        tot = int(c_all.shape[0])
        nb = tot // B
        rem = tot % B
        if nb > 0:
            n_fl = nb * B
            self._write_blocks_disk(
                c_all[:n_fl].reshape(nb, B, self.d_c),
                pe_all[:n_fl].reshape(nb, B, self.d_pe),
                cs_all[:n_fl].reshape(nb, B),
                ps_all[:n_fl].reshape(nb, B),
                pos_all[:n_fl].reshape(nb, B),
            )
        if rem:
            self._set_tail(
                rem, c_all[-rem:], pe_all[-rem:], cs_all[-rem:], ps_all[-rem:], pos_all[-rem:]
            )
        elif self._tail_n:
            self._set_tail(0)
        self._n_cold = self._n_blocks * B + self._tail_n

    def _gather_cold_indices(
        self,
        sel_idx: np.ndarray,  # sorted unique indices in [0, _n_cold)
        cached_blks: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Gather & dequantize cold `(c_KV, k_pe)` tokens into GPU `self.dtype`."""
        m = int(sel_idx.size)
        if m == 0:
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
            )
        if not self.is_disk:
            c_i8 = self._ram_c[sel_idx]
            pe_i8 = self._ram_pe[sel_idx]
            cs = self._ram_cs[sel_idx]
            ps = self._ram_ps[sel_idx]
        else:
            B = self.box_block_size
            n_disk_tok = self._n_blocks * B
            disk_mask = sel_idx < n_disk_tok
            disk_idx = sel_idx[disk_mask]
            tail_idx = sel_idx[~disk_mask] - n_disk_tok

            c_l, pe_l, cs_l, ps_l = [], [], [], []
            if disk_idx.size > 0:
                block, row = np.divmod(disk_idx, B)
                if cached_blks is None:
                    ids, index = np.unique(block, return_inverse=True)
                    records = self._read_blocks_disk(ids)
                else:
                    ids, records = cached_blks
                    index = np.searchsorted(ids, block)
                # Expanded spans can cross into uncached blocks. Read only
                # those neighbors, never copy the whole candidate archive.
                hit = (index < ids.size) & (ids[np.minimum(index, ids.size - 1)] == block)
                complete = bool(hit.all())
                if not complete:
                    missing, extra = np.unique(block[~hit], return_inverse=True)
                    adjacent = self._read_blocks_disk(missing)

                def gather(field: str) -> np.ndarray:
                    if complete:
                        return records[field][index, row]
                    result = np.empty(
                        (block.size,) + records[field].shape[2:], records[field].dtype
                    )
                    result[hit] = records[field][index[hit], row[hit]]
                    result[~hit] = adjacent[field][extra, row[~hit]]
                    return result

                c_l.append(gather("c"))
                pe_l.append(gather("pe"))
                cs_l.append(gather("cs"))
                ps_l.append(gather("ps"))
            if tail_idx.size > 0:
                c_l.append(self._tail_c[tail_idx])
                pe_l.append(self._tail_pe[tail_idx])
                cs_l.append(self._tail_cs[tail_idx])
                ps_l.append(self._tail_ps[tail_idx])

            if len(c_l) == 1:
                c_i8, pe_i8, cs, ps = c_l[0], pe_l[0], cs_l[0], ps_l[0]
            else:
                c_i8 = np.concatenate(c_l, axis=0)
                pe_i8 = np.concatenate(pe_l, axis=0)
                cs = np.concatenate(cs_l, axis=0)
                ps = np.concatenate(ps_l, axis=0)

        c_mx = (
            mx.array(c_i8).astype(mx.float32) * mx.array(cs).astype(mx.float32)[:, None]
        ).astype(self.dtype)
        pe_mx = (
            mx.array(pe_i8).astype(mx.float32) * mx.array(ps).astype(mx.float32)[:, None]
        ).astype(self.dtype)
        return c_mx, pe_mx

    def _select_candidate_blocks_disk(
        self,
        qc_mx: mx.array,  # (N_Q, d_c) bfloat16
        qpe_mx: mx.array,  # (N_Q, d_pe) bfloat16
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
    ) -> np.ndarray:
        """Rank disk blocks by bounding box and midpoint scores."""
        nb = self._n_blocks
        if nb == 0:
            return np.empty((0,), dtype=np.int32)
        if top_blocks_per_q <= 0 or nb <= top_blocks_per_q:
            return np.arange(nb, dtype=np.int32)

        qc_pos, qc_neg = mx.maximum(qc_mx, 0.0), mx.minimum(qc_mx, 0.0)
        qpe_pos, qpe_neg = mx.maximum(qpe_mx, 0.0), mx.minimum(qpe_mx, 0.0)
        half = mx.array(0.5, dtype=mx.bfloat16)

        k_ub = max(1, top_blocks_per_q // 2)
        k_mid = max(1, top_blocks_per_q - k_ub)
        top_ub_v: list[np.ndarray] = []
        top_ub_i: list[np.ndarray] = []
        top_md_v: list[np.ndarray] = []
        top_md_i: list[np.ndarray] = []
        xsz = self._box_bytes

        for b0 in range(0, nb, chunk_blocks):
            b1 = min(b0 + chunk_blocks, nb)
            cnt = b1 - b0
            raw = _pread_all(self._box_fd, cnt * xsz, b0 * xsz)
            boxes = np.frombuffer(raw, dtype=self._box_dtype, count=cnt)

            c_min = mx.array(boxes["c_min"]).astype(mx.bfloat16)
            c_max = mx.array(boxes["c_max"]).astype(mx.bfloat16)
            pe_min = mx.array(boxes["pe_min"]).astype(mx.bfloat16)
            pe_max = mx.array(boxes["pe_max"]).astype(mx.bfloat16)
            cs = mx.array(boxes["c_scale"]).astype(mx.float32)
            ps = mx.array(boxes["pe_scale"]).astype(mx.float32)

            # Estimate a block upper bound using the sign of each query component.
            ub_c = (mx.matmul(qc_pos, c_max.T) + mx.matmul(qc_neg, c_min.T)).astype(
                mx.float32
            ) * cs[None, :]
            ub_pe = (mx.matmul(qpe_pos, pe_max.T) + mx.matmul(qpe_neg, pe_min.T)).astype(
                mx.float32
            ) * ps[None, :]
            ub = ub_c + ub_pe

            # Score the box midpoint as a second estimate using the same index.
            c_mid = (c_min + c_max) * half
            pe_mid = (pe_min + pe_max) * half
            mid = (
                mx.matmul(qc_mx, c_mid.T).astype(mx.float32) * cs[None, :]
                + mx.matmul(qpe_mx, pe_mid.T).astype(mx.float32) * ps[None, :]
            )

            ku_c = min(k_ub, cnt)
            km_c = min(k_mid, cnt)
            if ku_c >= cnt:
                iu = mx.broadcast_to(mx.arange(cnt, dtype=mx.int32)[None, :], ub.shape)
                vu = ub
            else:
                iu = mx.argpartition(-ub, ku_c - 1, axis=1)[:, :ku_c]
                vu = mx.take_along_axis(ub, iu, axis=1)
            if km_c >= cnt:
                im = mx.broadcast_to(mx.arange(cnt, dtype=mx.int32)[None, :], mid.shape)
                vm = mid
            else:
                im = mx.argpartition(-mid, km_c - 1, axis=1)[:, :km_c]
                vm = mx.take_along_axis(mid, im, axis=1)
            if cnt == nb:
                # No chunk merge. Only block numbers need to cross to the CPU.
                mx.eval(iu, im)
                return np.union1d(np.asarray(iu), np.asarray(im)).astype(np.int32)
            mx.eval(iu, vu, im, vm)
            top_ub_v.append(np.array(vu))
            top_ub_i.append(np.array(iu, dtype=np.int32) + b0)
            top_md_v.append(np.array(vm))
            top_md_i.append(np.array(im, dtype=np.int32) + b0)

        def _merge(vs: list[np.ndarray], is_: list[np.ndarray], kf: int) -> np.ndarray:
            if len(vs) == 1:
                return is_[0].reshape(-1)
            av = np.concatenate(vs, axis=1)
            ai = np.concatenate(is_, axis=1)
            k_take = min(kf, av.shape[1])
            part = np.argpartition(-av, k_take - 1, axis=1)[:, :k_take]
            return np.take_along_axis(ai, part, axis=1).reshape(-1)

        cand_u = _merge(top_ub_v, top_ub_i, k_ub)
        cand_m = _merge(top_md_v, top_md_i, k_mid)
        return np.unique(np.concatenate([cand_u, cand_m])).astype(np.int32)

    def query_cold(
        self,
        q_nope_abs: mx.array,  # (H, L_q, d_c) or (N_Q, d_c)
        q_pe: mx.array,  # (H, L_q, d_pe) or (N_Q, d_pe)
        *,
        k_per_q: int | None = None,
        top_tokens: int | None = None,
        expand_lo: int | None = None,
        expand_hi: int | None = None,
        chunk_toks: int = 16384,
        decode_rows: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Rank candidates in selected blocks and retrieve neighboring rows."""
        n = self._n_cold
        if n == 0:
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
            )

        kpq = self.k_per_query if k_per_q is None else int(k_per_q)
        ttok = self.top_tokens if top_tokens is None else int(top_tokens)
        elo = self.expand_lo if expand_lo is None else int(expand_lo)
        ehi = self.expand_hi if expand_hi is None else int(expand_hi)

        limit = self.max_l4_tokens if decode_rows is None else min(decode_rows, self.max_l4_tokens)
        if n <= min(max(kpq, ttok), limit):
            return self._gather_cold_indices(np.arange(n, dtype=np.int32))

        # Keep queries on the GPU through both ranking stages.
        qc_mx = q_nope_abs.reshape(-1, self.d_c).astype(mx.bfloat16)
        qpe_mx = q_pe.reshape(-1, self.d_pe).astype(mx.bfloat16)

        blk_cache = None
        if self.is_disk:
            B = self.box_block_size
            top_b = (
                max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2)
                if self.box_top_blocks > 0
                else 0
            )
            if decode_rows is not None and limit < ttok and top_b:
                # A one-token refresh retains a much smaller union. Share the
                # candidate budget across heads, with both channels per head.
                top_b = max(2, math.ceil(top_b / qc_mx.shape[0]))
            cand_blks = self._select_candidate_blocks_disk(qc_mx, qpe_mx, top_blocks_per_q=top_b)
            blks_data = self._read_blocks_disk(cand_blks)
            blk_cache = (cand_blks, blks_data)

            c_parts, pe_parts, cs_parts, ps_parts, gidx_parts = [], [], [], [], []
            if cand_blks.size > 0:
                c_parts.append(blks_data["c"].reshape(-1, self.d_c))
                pe_parts.append(blks_data["pe"].reshape(-1, self.d_pe))
                cs_parts.append(blks_data["cs"].reshape(-1))
                ps_parts.append(blks_data["ps"].reshape(-1))
                gidx_parts.append(
                    (cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
                )
            if self._tail_n > 0:
                tn = self._tail_n
                c_parts.append(self._tail_c[:tn])
                pe_parts.append(self._tail_pe[:tn])
                cs_parts.append(self._tail_cs[:tn])
                ps_parts.append(self._tail_ps[:tn])
                gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))

            c_cand = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0)
            pe_cand = pe_parts[0] if len(pe_parts) == 1 else np.concatenate(pe_parts, axis=0)
            cs_cand = cs_parts[0] if len(cs_parts) == 1 else np.concatenate(cs_parts, axis=0)
            ps_cand = ps_parts[0] if len(ps_parts) == 1 else np.concatenate(ps_parts, axis=0)
            gidx_cand = (
                gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            )
        else:
            c_cand = self._ram_c[:n]
            pe_cand = self._ram_pe[:n]
            cs_cand = self._ram_cs[:n]
            ps_cand = self._ram_ps[:n]
            gidx_cand = np.arange(n, dtype=np.int32)

        nc = int(c_cand.shape[0])
        if nc == 0:
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
            )

        # Rank int8 candidates in absorbed query space.
        top_vals: list[np.ndarray] = []
        top_idxs: list[np.ndarray] = []
        for s0 in range(0, nc, chunk_toks):
            s1 = min(s0 + chunk_toks, nc)
            c_blk = mx.array(c_cand[s0:s1]).astype(mx.bfloat16)
            pe_blk = mx.array(pe_cand[s0:s1]).astype(mx.bfloat16)
            cs_blk = mx.array(cs_cand[s0:s1]).astype(mx.float32)
            ps_blk = mx.array(ps_cand[s0:s1]).astype(mx.float32)

            lg = (
                mx.matmul(qc_mx, c_blk.T).astype(mx.float32) * cs_blk[None, :]
                + mx.matmul(qpe_mx, pe_blk.T).astype(mx.float32) * ps_blk[None, :]
            )
            # Peak-subtract per query vector so every head's top match scores 0.0
            lg_norm = lg - mx.max(lg, axis=1, keepdims=True)
            k_c = min(kpq, s1 - s0)
            if k_c >= s1 - s0:
                idx_c = mx.broadcast_to(mx.arange(s1 - s0, dtype=mx.int32)[None, :], lg_norm.shape)
                val_c = lg_norm
            else:
                idx_c = mx.argpartition(-lg_norm, k_c - 1, axis=1)[:, :k_c]
                val_c = mx.take_along_axis(lg_norm, idx_c, axis=1)
            mx.eval(idx_c, val_c)
            top_vals.append(np.array(val_c))
            top_idxs.append(gidx_cand[np.array(idx_c, dtype=np.int32) + s0])

        if len(top_vals) == 1:
            all_v = top_vals[0]
            all_i = top_idxs[0]
        else:
            all_v = np.concatenate(top_vals, axis=1)
            all_i = np.concatenate(top_idxs, axis=1)
            k_f = min(kpq, all_v.shape[1])
            part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
            all_v = np.take_along_axis(all_v, part, axis=1)
            all_i = np.take_along_axis(all_i, part, axis=1)

        # Rank unique seed hits by best peak-normalized score across all query vectors.
        # When querying a multi-token prompt tail (H, L_q, D), prioritize the final token (L_q - 1)
        # to give its retrieval heads priority over generic prefix tokens.
        if q_nope_abs.ndim == 3 and int(q_nope_abs.shape[1]) > 1:
            H_q, L_q = int(q_nope_abs.shape[0]), int(q_nope_abs.shape[1])
            row_is_last = np.zeros((H_q, L_q), dtype=np.float32)
            row_is_last[:, -1] = 1.0
            # Give final-token matches a strict tie-break bonus over earlier prompt tokens
            all_v = all_v + row_is_last.reshape(-1, 1) * 0.5

        flat_i = all_i.reshape(-1)
        flat_v = all_v.reshape(-1)
        order = np.argsort(-flat_v)
        flat_i = flat_i[order]
        # Bound the number of seeds before expanding neighboring spans.
        span_w = max(1, (ehi - elo + 1)) if (elo < 0 or ehi > 0) else 1
        max_seeds = max(ttok, self.max_l4_tokens // span_w)
        _, first_pos = np.unique(flat_i, return_index=True)
        seeds_sorted_by_score = flat_i[np.sort(first_pos)]
        seeds = seeds_sorted_by_score[:max_seeds]

        if elo < 0 or ehi > 0:
            offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
            expanded = np.clip(seeds[:, None] + offsets, 0, n - 1).reshape(-1)
            sel = np.unique(expanded).astype(np.int32)
        else:
            sel = np.sort(seeds).astype(np.int32)

        if sel.size > limit:
            # Retain highest-priority seeds + their expansions within cap.
            keep_seeds = seeds[: max(1, limit // span_w)]
            if elo < 0 or ehi > 0:
                offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
                sel = np.unique(
                    np.clip(keep_seeds[:, None] + offsets, 0, n - 1).reshape(-1)
                ).astype(np.int32)
            else:
                sel = np.sort(keep_seeds).astype(np.int32)

        return self._gather_cold_indices(sel[:limit], cached_blks=blk_cache)

    # --- Public update / attend / truncate ---

    def _evictions(self, count: int) -> tuple[int, int]:
        """Return sink duplicates and spillable rows, using absolute positions."""
        excess = max(0, count - self.hot_window)
        skip = min(excess, max(0, self.sink - self.hot_start))
        spill = excess - skip
        if self.is_disk:
            spill -= (spill + self._tail_n) % self.box_block_size
        return skip, max(0, spill)

    def _append_one(self, c: mx.array, pe: mx.array) -> None:
        # At most B-1 pending rows. The spare slot lets attention see the old
        # window before we retire a full block. Allocate only on first decode.
        cap = self.hot_window + (self.box_block_size if self.is_disk else 1)
        n = self.offset - self.hot_start
        if self._hot_c.shape[0] != cap:
            self._hot_c = mx.pad(self._hot_c, [(0, cap - n), (0, 0)])
            self._hot_pe = mx.pad(self._hot_pe, [(0, cap - n), (0, 0)])
            self._head = 0

        skip, spill = self._evictions(n + 1)
        if spill:
            start = (self._head + skip) % cap
            end = start + spill

            def exiting(buf: mx.array) -> mx.array:
                if end <= cap:
                    return buf[start:end]
                return mx.concatenate([buf[start:], buf[: end - cap]])

            self._append_cold(
                exiting(self._hot_c), exiting(self._hot_pe), self.hot_pos[skip : skip + spill]
            )
            # Appends cannot invalidate existing cold rows. Refresh on the
            # configured cadence, even when it spans multiple disk blocks.

        i = (self._head + n) % cap
        self._hot_c[i : i + 1] = c
        self._hot_pe[i : i + 1] = pe
        self._head = (self._head + skip + spill) % cap
        self.hot_start += skip + spill
        self.offset += 1
        self.hot_pos = mx.arange(self.hot_start, self.offset, dtype=mx.int32)

    def update(self, c_kv: mx.array, k_pe: mx.array) -> None:
        """Append new `(c_KV, k_pe)` tokens into L0 / L1_hot / L4 without running attention."""
        if c_kv.ndim == 4:
            c_2 = c_kv[0, 0]
            pe_2 = k_pe[0, 0]
        elif c_kv.ndim == 3:
            c_2 = c_kv[0]
            pe_2 = k_pe[0]
        else:
            c_2 = c_kv
            pe_2 = k_pe

        L = int(c_2.shape[0])
        if L == 0:
            return
        t0 = self.offset
        c_s = c_2.astype(self.dtype)
        pe_s = pe_2.astype(self.dtype)

        # Update L0 sinks
        if t0 < self.sink:
            take = min(self.sink - t0, L)
            parts_c = []
            parts_pe = []
            if t0 > 0:
                parts_c.append(self.sink_c[:t0])
                parts_pe.append(self.sink_pe[:t0])
            parts_c.append(c_s[:take])
            parts_pe.append(pe_s[:take])
            rem = self.sink - (t0 + take)
            if rem > 0:
                parts_c.append(self.sink_c[t0 + take :])
                parts_pe.append(self.sink_pe[t0 + take :])
            self.sink_c = mx.contiguous(mx.concatenate(parts_c, axis=0))
            self.sink_pe = mx.contiguous(mx.concatenate(parts_pe, axis=0))
            self.n_sink = min(self.sink, t0 + take)

        if L == 1 and self.hot_window > 0:
            self._append_one(c_s, pe_s)
            return

        n = t0 - self.hot_start
        skip, spill = self._evictions(n + L)
        c = mx.concatenate([self.hot_c, c_s]) if n else c_s
        pe = mx.concatenate([self.hot_pe, pe_s]) if n else pe_s
        cut = skip + spill
        if spill:
            pos = mx.arange(self.hot_start + skip, self.hot_start + cut, dtype=mx.int32)
            self._append_cold(c[skip:cut], pe[skip:cut], pos)
            self._dec_c = self._dec_pe = None
            self._dec_age = 0

        self.offset += L
        self.hot_start += cut
        # Slicing a contiguous prefill tensor can pin its entire allocation.
        if cut:
            keep = mx.arange(cut, n + L, dtype=mx.int32)
            c, pe = mx.take(c, keep, axis=0), mx.take(pe, keep, axis=0)
        self.hot_c, self.hot_pe = c, pe
        self.hot_pos = mx.arange(self.hot_start, self.offset, dtype=mx.int32)
        if L > 1:
            mx.eval(self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos)

    def fetch_active_latents(
        self,
        q_nope_abs_or_fn: Any,  # mx.array (B, H, L, d_c) OR lazy callable () -> mx.array
        q_pe: mx.array,  # (B, H, L, d_pe)
        c_cur: mx.array,  # (L, d_c)
        pe_cur: mx.array,  # (L, d_pe)
        *,
        query_l4: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Assemble compact disjoint `(K_c, K_pe)` over L0 U L4_paged U L1_hot U current.

        `q_nope_abs_or_fn` is invoked lazily ONLY when an L4 cold lookup/refresh actually occurs,
        avoiding any `W_UK` dequantization overhead during hot-window steps or cached decode steps.
        """
        L = int(c_cur.shape[0])
        c_parts: list[mx.array] = []
        pe_parts: list[mx.array] = []

        # 1. L0 sinks strictly older than L1_hot (100% disjoint)
        dedupe_cut = self.hot_start
        sk_lim = min(self.n_sink, dedupe_cut)
        if sk_lim > 0:
            c_parts.append(self.sink_c[:sk_lim])
            pe_parts.append(self.sink_pe[:sk_lim])

        # 2. L4 cold archive demand-paging (tokens strictly in [sink .. hot_start))
        if query_l4 and self._n_cold > 0:
            if L == 1:
                if self._dec_c is None or self._dec_age >= self.refresh_interval:
                    q_abs = q_nope_abs_or_fn() if callable(q_nope_abs_or_fn) else q_nope_abs_or_fn
                    lc, lpe = self.query_cold(q_abs[0], q_pe[0], decode_rows=self._decode_rows)
                    self._dec_c = lc
                    self._dec_pe = lpe
                    self._dec_age = 0
                if self._dec_c is not None and int(self._dec_c.shape[0]) > 0:
                    c_parts.append(self._dec_c)
                    pe_parts.append(self._dec_pe)
                self._dec_age += 1
            else:
                q_abs = q_nope_abs_or_fn() if callable(q_nope_abs_or_fn) else q_nope_abs_or_fn
                # Query the final entity + answer-predicting tail (<= 12 tokens) with final-token priority
                # to retain multi-token names while giving the final query priority.
                q_tail_n = min(L, 12)
                lc, lpe = self.query_cold(
                    q_abs[0, :, L - q_tail_n :, :],
                    q_pe[0, :, L - q_tail_n :, :],
                )
                mx.eval(lc, lpe)
                if int(lc.shape[0]) > 0:
                    c_parts.append(lc)
                    pe_parts.append(lpe)
                    # Keep only rows most relevant to the final query. The
                    # prompt itself still attends to the full retrieved union.
                    if lc.shape[0] > self._decode_rows:
                        qc = q_abs[0, :, -1].astype(self.dtype)
                        qp = q_pe[0, :, -1].astype(self.dtype)
                        logits = qc @ lc.T + qp @ lpe.T
                        scores = mx.max(logits - mx.max(logits, axis=1, keepdims=True), axis=0)
                        best = mx.argpartition(-scores, self._decode_rows - 1)[: self._decode_rows]
                        lc, lpe = lc[best], lpe[best]
                        mx.eval(lc, lpe)
                    self._dec_c = lc
                    self._dec_pe = lpe
                    self._dec_age = 0
                else:
                    self._dec_c = None
                    self._dec_pe = None
                    self._dec_age = 0

        # 3. L1_hot chronological window
        n_hot = int(self.hot_pos.shape[0])
        if n_hot > 0:
            c_parts.extend(self._hot_parts(self._hot_c))
            pe_parts.extend(self._hot_parts(self._hot_pe))

        # 4. Current incoming tokens
        c_parts.append(c_cur.astype(self.dtype))
        pe_parts.append(pe_cur.astype(self.dtype))

        K_c = c_parts[0] if len(c_parts) == 1 else mx.concatenate(c_parts, axis=0)
        K_pe = pe_parts[0] if len(pe_parts) == 1 else mx.concatenate(pe_parts, axis=0)
        return K_c, K_pe

    def update_and_attend(
        self,
        q_nope_abs: mx.array,  # (B, H, L, d_c)
        q_pe: mx.array,  # (B, H, L, d_pe)
        c_kv: mx.array,  # (B, 1, L, d_c) or (B, L, d_c) or (L, d_c)
        k_pe: mx.array,  # (B, 1, L, d_pe) or (B, L, d_pe) or (L, d_pe)
        scale: float,
        *,
        query_l4: bool = True,
    ) -> mx.array:
        """Attend over strictly disjoint L0 U L4_paged U L1_hot U current, then update cache."""
        B, _, L, _ = q_nope_abs.shape
        assert B == 1, "HorizonMLACache currently expects batch size B=1"

        if c_kv.ndim == 4:
            c_cur = c_kv[0, 0]
            pe_cur = k_pe[0, 0]
        elif c_kv.ndim == 3:
            c_cur = c_kv[0]
            pe_cur = k_pe[0]
        else:
            c_cur = c_kv
            pe_cur = k_pe

        K_c, K_pe = self.fetch_active_latents(q_nope_abs, q_pe, c_cur, pe_cur, query_l4=query_l4)
        out = mla_absorbed_attention(
            q_nope_abs,
            q_pe,
            K_c[None, None, :, :],
            K_pe[None, None, :, :],
            scale=scale,
            mask="causal" if L > 1 else None,
        )

        # Update cache with incoming tokens
        self.update(c_cur, pe_cur)
        return out

    def truncate(self, n: int) -> None:
        """Roll cache back to exactly `n` tokens, restoring L1_hot from L0/L4 if needed."""
        n = max(0, min(int(n), self.offset))
        if n == self.offset:
            return
        self._dec_c = None
        self._dec_pe = None
        self._dec_age = 0

        if n == 0:
            self.offset = 0
            self.n_sink = 0
            self.hot_start = 0
            self.sink_c = mx.zeros((self.sink, self.d_c), dtype=self.dtype)
            self.sink_pe = mx.zeros((self.sink, self.d_pe), dtype=self.dtype)
            self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
            self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
            self.hot_pos = mx.zeros((0,), dtype=mx.int32)
            self._truncate_cold(0)
            return

        if n >= self.hot_start:
            keep = n - self.hot_start
            self.hot_c, self.hot_pe = self.hot_c[:keep], self.hot_pe[:keep]
            self.hot_pos = mx.contiguous(self.hot_pos[:keep])
            self.n_sink = min(self.n_sink, n)
            self.offset = n
            return

        # Deep rollback into L4 (and possibly L0): reconstruct L1_hot cleanly
        raw_start = max(0, n - self.hot_window)
        if self.is_disk and raw_start > self.sink:
            B = self.box_block_size
            new_hot_start = self.sink + ((raw_start - self.sink) // B) * B
        else:
            new_hot_start = raw_start

        hot_c_parts: list[mx.array] = []
        hot_pe_parts: list[mx.array] = []
        # Portion from L0 sinks: [new_hot_start .. min(n, sink))
        if new_hot_start < self.sink:
            hi_sk = min(n, self.sink)
            hot_c_parts.append(self.sink_c[new_hot_start:hi_sk])
            hot_pe_parts.append(self.sink_pe[new_hot_start:hi_sk])
        # Portion from L4 cold store: [max(new_hot_start, sink) .. n)
        if n > self.sink:
            c_lo = max(new_hot_start, self.sink) - self.sink
            c_hi = n - self.sink
            if c_hi > c_lo:
                idx = np.arange(c_lo, c_hi, dtype=np.int32)
                rc, rpe = self._gather_cold_indices(idx)
                hot_c_parts.append(rc)
                hot_pe_parts.append(rpe)

        if hot_c_parts:
            self.hot_c = mx.contiguous(
                hot_c_parts[0] if len(hot_c_parts) == 1 else mx.concatenate(hot_c_parts, axis=0)
            )
            self.hot_pe = mx.contiguous(
                hot_pe_parts[0] if len(hot_pe_parts) == 1 else mx.concatenate(hot_pe_parts, axis=0)
            )
            self.hot_pos = mx.arange(new_hot_start, n, dtype=mx.int32)
        else:
            self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
            self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
            self.hot_pos = mx.zeros((0,), dtype=mx.int32)

        new_cold_len = max(0, new_hot_start - self.sink)
        self._truncate_cold(new_cold_len)
        self.hot_start = new_hot_start
        self.n_sink = min(self.n_sink, n)
        self.offset = n
        mx.eval(self.hot_c, self.hot_pe, self.hot_pos)

    def _truncate_cold(self, new_n: int) -> None:
        new_n = max(0, min(int(new_n), self._n_cold))
        if new_n == self._n_cold:
            return
        if not self.is_disk:
            self._n_cold = new_n
            return
        B = self.box_block_size
        new_nb = new_n // B
        new_rem = new_n % B
        if new_nb < self._n_blocks and new_rem > 0:
            blk = self._read_blocks_disk(np.array([new_nb], dtype=np.int32))[0]
            self._set_tail(new_rem, blk["c"], blk["pe"], blk["cs"], blk["ps"], blk["pos"])
        elif new_rem:
            self._set_tail(
                new_rem, self._tail_c, self._tail_pe, self._tail_cs, self._tail_ps, self._tail_pos
            )
        elif self._tail_n:
            self._set_tail(0)
        self._n_blocks = new_nb
        self._n_cold = new_n
        if self._owns_fds and self._blk_fd >= 0 and self._box_fd >= 0:
            os.ftruncate(self._blk_fd, self._n_blocks * self._blk_bytes)
            os.ftruncate(self._box_fd, self._n_blocks * self._box_bytes)


def _extract_kv_b_weights(
    kv_b_proj: nn.Module,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
) -> tuple[mx.array, mx.array]:
    """Extract (W_UK, W_UV) from a DeepSeek-V2 style `kv_b_proj` Linear or QuantizedLinear."""
    if hasattr(kv_b_proj, "bits") and hasattr(kv_b_proj, "scales"):
        w = mx.dequantize(
            kv_b_proj.weight,
            kv_b_proj.scales,
            getattr(kv_b_proj, "biases", None),
            group_size=kv_b_proj.group_size,
            bits=kv_b_proj.bits,
            mode=getattr(kv_b_proj, "mode", "affine"),
        )
    else:
        w = kv_b_proj.weight
    w3 = w.reshape(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    w_uk = w3[:, :qk_nope_head_dim, :]  # (H, d_nope, d_c)
    w_uv = w3[:, qk_nope_head_dim:, :]  # (H, d_v, d_c)
    return w_uk, w_uv


def _v2_decode(
    attn: nn.Module,
    cache: HorizonMLACache,
    q_nope: mx.array,
    q_pe: mx.array,
    c_cur: mx.array,
    pe_cur: mx.array,
) -> mx.array:
    """Absorb V2's per-head key/value maps on the two single-token operands."""
    proj = attn.kv_b_proj
    heads, d_nope = q_nope.shape[1], q_nope.shape[-1]
    rows = d_nope + attn.v_head_dim

    if hasattr(proj, "bits") and hasattr(proj, "scales"):
        # Packed groups run along the latent axis. Slice output rows only,
        # so both multiplies use the original quantization without repacking.
        def project(x: mx.array, value: bool) -> mx.array:
            part = slice(d_nope, None) if value else slice(None, d_nope)

            def view(t: mx.array) -> mx.array:
                return t.reshape(heads, rows, -1)[:, part]

            biases = getattr(proj, "biases", None)
            return mx.quantized_matmul(
                x,
                view(proj.weight),
                view(proj.scales),
                None if biases is None else view(biases),
                transpose=value,
                group_size=proj.group_size,
                bits=proj.bits,
                mode=getattr(proj, "mode", "affine"),
            )
    else:
        uk, uv = _extract_kv_b_weights(proj, heads, d_nope, attn.v_head_dim, attn.kv_lora_rank)

        def project(x: mx.array, value: bool) -> mx.array:
            return x @ (uv.swapaxes(-1, -2) if value else uk)

    qa = project(q_nope[0], False)
    c, pe = cache.fetch_active_latents(qa[None], q_pe, c_cur, pe_cur)
    # All heads share K/V. Using 2D products avoids a repeated rotary key and
    # the generic SDPA fallback for 576-wide keys and 512-wide values.
    c = c.astype(qa.dtype)
    scores = qa[:, 0] @ c.T + q_pe[0, :, 0] @ pe.astype(qa.dtype).T
    probs = mx.softmax(scores * float(attn.scale), axis=-1, precise=True)
    return project((probs @ c)[:, None], True)[None]


class HorizonMLAAttention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around DeepSeek-V2 / V3 / Kimi-K2 MLA attention."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self._orig = orig_attn

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonMLACache):
            return self._orig(x, mask=mask, cache=cache)

        attn = self._orig
        B, L, _ = x.shape
        assert B == 1, "HorizonMLAAttention currently expects batch size B=1"

        num_heads = int(getattr(attn, "num_heads", None) or attn.n_heads)
        q_head_dim = int(attn.q_head_dim)
        qk_nope_head_dim = int(attn.qk_nope_head_dim)
        qk_rope_head_dim = int(attn.qk_rope_head_dim)
        kv_lora_rank = int(attn.kv_lora_rank)
        v_head_dim = int(attn.v_head_dim)

        # 1. Query projections
        if getattr(attn, "q_lora_rank", None) is None:
            q = attn.q_proj(x)
        else:
            q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x)))
        q = q.reshape(B, L, num_heads, q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [qk_nope_head_dim], axis=-1)

        # 2. Compressed latent c_KV + shared rotary key k_pe
        compressed_kv = attn.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [kv_lora_rank], axis=-1)
        c_kv = attn.kv_a_layernorm(compressed_kv)
        k_pe = k_pe.reshape(B, L, 1, qk_rope_head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset
        q_pe = attn.rope(q_pe, offset=offset)
        k_pe = attn.rope(k_pe, offset=offset)

        # 3. Fetch compact active latents (L0 U L4_paged U L1_hot U current) and attend.
        c_cur = c_kv[0]  # (L, kv_lora_rank)
        pe_cur = k_pe[0, 0]  # (L, qk_rope_head_dim)
        act_dtype = x.dtype

        if hasattr(attn, "embed_q") and hasattr(attn, "unembed_out"):
            # DeepSeek-V3 / Kimi-K2 path (MultiLinear embed_q / unembed_out)
            q_nope_abs_cache: list[mx.array] = []

            def _get_q_abs_v3() -> mx.array:
                if not q_nope_abs_cache:
                    q_nope_abs_cache.append(attn.embed_q(q_nope))
                return q_nope_abs_cache[0]

            K_c, K_pe = cache.fetch_active_latents(
                _get_q_abs_v3, q_pe, c_cur, pe_cur, query_l4=(L <= 64)
            )
            if L == 1:
                q_abs = _get_q_abs_v3()
                out_latent = mla_absorbed_attention(
                    q_abs,
                    q_pe,
                    K_c[None, None, :, :],
                    K_pe[None, None, :, :],
                    scale=float(attn.scale),
                    mask=None,
                )
                out = attn.unembed_out(out_latent.astype(act_dtype))
            else:
                kc_4 = K_c.astype(act_dtype)[None, None, :, :]
                k_nope = attn.embed_q(kc_4, transpose=False)
                values = attn.unembed_out(kc_4)
                k_pe_exp = mx.repeat(K_pe.astype(act_dtype)[None, None, :, :], num_heads, axis=1)
                keys = mx.concatenate([k_nope, k_pe_exp], axis=-1)
                queries = mx.concatenate([q_nope, q_pe], axis=-1)
                out = mx.fast.scaled_dot_product_attention(
                    queries, keys, values, scale=float(attn.scale), mask="causal"
                )
        elif L == 1 and getattr(attn.kv_b_proj, "bias", None) is None:
            out = _v2_decode(attn, cache, q_nope, q_pe, c_cur, pe_cur)
        else:
            # DeepSeek-V2 / V2-Lite path (native kv_b_proj — reuse the original packed weights)
            def _get_q_abs_v2() -> mx.array:
                w_uk, _ = _extract_kv_b_weights(
                    attn.kv_b_proj, num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank
                )
                return mx.matmul(q_nope.astype(w_uk.dtype), w_uk)

            K_c, K_pe = cache.fetch_active_latents(
                _get_q_abs_v2, q_pe, c_cur, pe_cur, query_l4=(L <= 64)
            )
            P = int(K_c.shape[0])
            kv_exp = attn.kv_b_proj(K_c.astype(act_dtype))
            kv_exp = kv_exp.reshape(1, P, num_heads, qk_nope_head_dim + v_head_dim).transpose(
                0, 2, 1, 3
            )
            k_nope, values = mx.split(kv_exp, [qk_nope_head_dim], axis=-1)
            k_pe_exp = mx.repeat(K_pe.astype(act_dtype)[None, None, :, :], num_heads, axis=1)
            keys = mx.concatenate([k_nope, k_pe_exp], axis=-1)
            queries = mx.concatenate([q_nope, q_pe], axis=-1)
            out = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=float(attn.scale), mask="causal" if L > 1 else None
            )

        # 4. Update strictly O(1) GPU L0/L1_hot + NVMe L4 cold blocks
        cache.update(c_cur, pe_cur)

        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(act_dtype)
        return attn.o_proj(out)


def _get_layers(model: nn.Module) -> list[nn.Module]:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return list(layers)
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "layers", None) is not None:
        return list(inner.layers)
    return []


def is_mla_attention(attn: Any) -> bool:
    if isinstance(attn, HorizonMLAAttention):
        return True
    return hasattr(attn, "kv_a_proj_with_mqa") or hasattr(attn, "kv_lora_rank")


def patch_mla_with_horizonkv(model: nn.Module) -> int:
    """Wrap all MLA attention layers of a loaded DeepSeek-V2/V3/Kimi-K2 model with HorizonMLAAttention."""
    patched = 0
    for layer in _get_layers(model):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_mla_attention(attn):
            if not isinstance(attn, HorizonMLAAttention):
                layer.self_attn = HorizonMLAAttention(attn)
            patched += 1
    return patched


def make_mla_horizonkv_cache(
    model: nn.Module,
    *,
    disk_dir: Path | None = None,
    sink: int = 16,
    hot_window: int = 512,
    refresh_interval: int = 16,
    box_block_size: int = 16,
    box_top_blocks: int = 96,
    top_tokens: int = 384,
    k_per_query: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
) -> list[HorizonMLACache]:
    """Create a per-layer list of `HorizonMLACache` objects for an MLA model."""
    caches: list[HorizonMLACache] = []
    base_dir = Path(disk_dir) if disk_dir is not None else None
    for li, layer in enumerate(_get_layers(model)):
        attn = getattr(layer, "self_attn", None)
        orig = attn._orig if isinstance(attn, HorizonMLAAttention) else attn
        d_c = int(getattr(orig, "kv_lora_rank", 512))
        d_pe = int(getattr(orig, "qk_rope_head_dim", 64))
        dp = (base_dir / f"L{li:02d}") if base_dir is not None else None
        caches.append(
            HorizonMLACache(
                kv_lora_rank=d_c,
                qk_rope_head_dim=d_pe,
                sink=sink,
                hot_window=hot_window,
                disk_path=dp,
                box_block_size=box_block_size,
                box_top_blocks=box_top_blocks,
                top_tokens=top_tokens,
                k_per_query=k_per_query,
                refresh_interval=refresh_interval,
                dtype=dtype,
            )
        )
    return caches


def prefill_mla_layerwise_l4(
    model: nn.Module,
    input_ids: mx.array,
    caches: list[HorizonMLACache],
    *,
    q_chunk: int = 1024,
) -> mx.array:
    """Run full causal prefill one layer at a time on a fresh cache.

    Query chunks share the current layer's expanded keys and values. Peak
    working memory still grows with context length.
    """
    assert input_ids.ndim == 2 and input_ids.shape[0] == 1, "Expected input_ids of shape (1, T)"
    T = int(input_ids.shape[1])
    inner = getattr(model, "model", model)
    h = inner.embed_tokens(input_ids)
    mx.eval(h)

    layers = _get_layers(model)
    for li, layer in enumerate(layers):
        raw_attn = layer.self_attn
        attn = raw_attn._orig if isinstance(raw_attn, HorizonMLAAttention) else raw_attn
        c = caches[li]
        num_heads = int(getattr(attn, "num_heads", None) or attn.n_heads)
        q_head_dim = int(attn.q_head_dim)
        qk_nope = int(attn.qk_nope_head_dim)
        qk_rope = int(attn.qk_rope_head_dim)
        kv_rank = int(attn.kv_lora_rank)
        act_dtype = h.dtype

        xn = layer.input_layernorm(h)
        mx.eval(xn)

        # 1. Project & spill this layer's compressed (c_KV, k_pe) in chunks into HorizonMLACache
        ckv_list: list[mx.array] = []
        kpe_list: list[mx.array] = []
        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            raw = attn.kv_a_proj_with_mqa(xn[:, s0:s1])
            cc, kp = mx.split(raw, [kv_rank], axis=-1)
            cc = attn.kv_a_layernorm(cc)
            kp = attn.rope(kp.reshape(1, s1 - s0, 1, qk_rope).transpose(0, 2, 1, 3), offset=s0)
            mx.eval(cc, kp)
            ckv_list.append(cc)
            kpe_list.append(kp)
            c.update(cc[0], kp[0, 0])

        c_all = (
            ckv_list[0] if len(ckv_list) == 1 else mx.concatenate(ckv_list, axis=1)
        )  # (1, T, d_c)
        pe_all = (
            kpe_list[0] if len(kpe_list) == 1 else mx.concatenate(kpe_list, axis=2)
        )  # (1, 1, T, d_pe)
        del ckv_list, kpe_list

        # 2. Run causal SDPA on query chunks against this layer’s full prefix.
        if hasattr(attn, "embed_q") and hasattr(attn, "unembed_out"):
            k_nope = attn.embed_q(c_all[:, None, :, :], transpose=False)
            vals = attn.unembed_out(c_all[:, None, :, :])
        else:
            # Expand kv_b_proj in chunks so peak transient stays bounded even at 64K-128K
            kn_p: list[mx.array] = []
            vl_p: list[mx.array] = []
            for s0 in range(0, T, 4096):
                s1 = min(s0 + 4096, T)
                kv_e = (
                    attn.kv_b_proj(c_all[0, s0:s1])
                    .reshape(1, s1 - s0, num_heads, -1)
                    .transpose(0, 2, 1, 3)
                )
                kn_s, vl_s = mx.split(kv_e, [qk_nope], axis=-1)
                mx.eval(kn_s, vl_s)
                kn_p.append(kn_s)
                vl_p.append(vl_s)
            k_nope = kn_p[0] if len(kn_p) == 1 else mx.concatenate(kn_p, axis=2)
            vals = vl_p[0] if len(vl_p) == 1 else mx.concatenate(vl_p, axis=2)
            del kn_p, vl_p

        keys = mx.concatenate([k_nope, mx.repeat(pe_all, num_heads, axis=1)], axis=-1)
        mx.eval(keys, vals)
        del c_all, pe_all, k_nope

        out_chunks: list[mx.array] = []
        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            x_sl = xn[:, s0:s1]
            if getattr(attn, "q_lora_rank", None) is None:
                q = attn.q_proj(x_sl)
            else:
                q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x_sl)))
            q = q.reshape(1, s1 - s0, num_heads, q_head_dim).transpose(0, 2, 1, 3)
            qn, qp = mx.split(q, [qk_nope], axis=-1)
            qp = attn.rope(qp, offset=s0)
            qs = mx.concatenate([qn, qp], axis=-1)
            o_c = mx.fast.scaled_dot_product_attention(
                qs, keys[:, :, :s1, :], vals[:, :, :s1, :], scale=float(attn.scale), mask="causal"
            )
            o_c = attn.o_proj(o_c.transpose(0, 2, 1, 3).reshape(1, s1 - s0, -1).astype(act_dtype))
            h_res = h[:, s0:s1] + o_c
            h_out = h_res + layer.mlp(layer.post_attention_layernorm(h_res))
            mx.eval(h_out)
            out_chunks.append(h_out)

        h = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=1)
        del keys, vals, xn, out_chunks
        mx.clear_cache()

    h_last = inner.norm(h[:, -1:, :])
    logits = (
        model.lm_head(h_last) if hasattr(model, "lm_head") else inner.embed_tokens.as_linear(h_last)
    )
    mx.eval(logits)
    return logits


def save_mla_session(caches: list[HorizonMLACache], session_dir: Path) -> Path:
    """Save hot arrays and references to the existing cold files."""
    import json

    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    layers_meta: list[dict[str, Any]] = []

    if not caches or any(
        not isinstance(c, HorizonMLACache) or not c.is_disk or not c._owns_fds for c in caches
    ):
        raise ValueError("Saving requires open disk-backed MLA caches")
    for li, c in enumerate(caches):
        lm: dict[str, Any] = {
            "type": "hkv_mla",
            "layer_idx": li,
            "d_c": int(c.d_c),
            "d_pe": int(c.d_pe),
            "sink": int(c.sink),
            "hot_window": int(c.hot_window),
            "box_block_size": int(c.box_block_size),
            "box_top_blocks": int(c.box_top_blocks),
            "top_tokens": int(c.top_tokens),
            "k_per_query": int(c.k_per_query),
            "expand_lo": int(c.expand_lo),
            "expand_hi": int(c.expand_hi),
            "max_l4_tokens": int(c.max_l4_tokens),
            "refresh_interval": int(c.refresh_interval),
            "offset": int(c.offset),
            "n_sink": int(c.n_sink),
            "hot_start": int(c.hot_start),
            "n_cold": int(c._n_cold),
            "n_blocks": int(c._n_blocks),
            "tail_n": int(c._tail_n),
            "disk_path": str(c.disk_path),
        }
        arrays[f"L{li:02d}_sink_c"] = np.array(c.sink_c.astype(mx.float16))
        arrays[f"L{li:02d}_sink_pe"] = np.array(c.sink_pe.astype(mx.float16))
        arrays[f"L{li:02d}_hot_c"] = np.array(c.hot_c.astype(mx.float16))
        arrays[f"L{li:02d}_hot_pe"] = np.array(c.hot_pe.astype(mx.float16))
        arrays[f"L{li:02d}_hot_pos"] = np.array(c.hot_pos, dtype=np.int32)
        if c._tail_n > 0:
            tn = c._tail_n
            arrays[f"L{li:02d}_tail_c"] = c._tail_c[:tn].copy()
            arrays[f"L{li:02d}_tail_pe"] = c._tail_pe[:tn].copy()
            arrays[f"L{li:02d}_tail_cs"] = c._tail_cs[:tn].copy()
            arrays[f"L{li:02d}_tail_ps"] = c._tail_ps[:tn].copy()
            arrays[f"L{li:02d}_tail_pos"] = c._tail_pos[:tn].copy()
        layers_meta.append(lm)

    np.savez(sdir / "state.npz", **arrays)
    (sdir / "meta.json").write_text(
        json.dumps({"version": 1, "family": "mla", "layers": layers_meta}, indent=2)
    )
    for c in caches:
        c._unlink_on_close = False
    return sdir


def _session_layers(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Check v1 layer records before opening any referenced files."""
    if not isinstance(meta, dict) or meta.get("family") != "mla" or meta.get("version") != 1:
        raise ValueError("Unsupported MLA session format")
    layers = meta.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Missing MLA session layers")
    numbers = (
        "layer_idx",
        "d_c",
        "d_pe",
        "sink",
        "hot_window",
        "box_block_size",
        "box_top_blocks",
        "top_tokens",
        "k_per_query",
        "expand_lo",
        "expand_hi",
        "max_l4_tokens",
        "refresh_interval",
        "offset",
        "n_sink",
        "hot_start",
        "n_cold",
        "n_blocks",
        "tail_n",
    )
    for i, layer in enumerate(layers):
        if (
            not isinstance(layer, dict)
            or layer.get("type") != "hkv_mla"
            or not isinstance(layer.get("disk_path"), str)
            or not layer["disk_path"]
            or any(not isinstance(layer.get(k), int) for k in numbers)
            or layer["layer_idx"] != i
        ):
            raise ValueError(f"Invalid MLA session metadata for layer {i}")
        block = layer["box_block_size"]
        if (
            block <= 0
            or not 0 <= layer["tail_n"] < block
            or layer["n_blocks"] < 0
            or layer["n_blocks"] * block + layer["tail_n"] != layer["n_cold"]
            or not 0 <= layer["hot_start"] <= layer["offset"]
            or layer["n_cold"] != max(0, layer["hot_start"] - layer["sink"])
        ):
            raise ValueError(f"Inconsistent MLA session offsets for layer {i}")
    return layers


def load_mla_session(
    session_dir: Path, refresh_interval: int | None = None
) -> list[HorizonMLACache]:
    """Reopen a trusted local session and its writable block files without prefill."""
    import json

    sdir = Path(session_dir)
    layers = _session_layers(json.loads((sdir / "meta.json").read_text()))
    with np.load(sdir / "state.npz", allow_pickle=False) as npz, ExitStack() as cleanup:
        caches: list[HorizonMLACache] = []
        for li, lm in enumerate(layers):
            dp = Path(lm["disk_path"])
            ri = int(lm["refresh_interval"]) if refresh_interval is None else int(refresh_interval)
            c = HorizonMLACache(
                kv_lora_rank=int(lm["d_c"]),
                qk_rope_head_dim=int(lm["d_pe"]),
                sink=int(lm["sink"]),
                hot_window=int(lm["hot_window"]),
                disk_path=None,  # Open existing session files below.
                box_block_size=int(lm["box_block_size"]),
                box_top_blocks=int(lm["box_top_blocks"]),
                top_tokens=int(lm["top_tokens"]),
                k_per_query=int(lm["k_per_query"]),
                expand_lo=int(lm["expand_lo"]),
                expand_hi=int(lm["expand_hi"]),
                max_l4_tokens=int(lm["max_l4_tokens"]),
                refresh_interval=ri,
                unlink_on_close=False,
            )
            cleanup.callback(c.close)
            _ensure_nofile(4096)
            c.disk_path = dp
            c._blk_file = Path(f"{dp}.mla.blk")
            c._box_file = Path(f"{dp}.mla.box")
            c._blk_fd = os.open(c._blk_file, os.O_RDWR | os.O_NOFOLLOW)
            c._box_fd = os.open(c._box_file, os.O_RDWR | os.O_NOFOLLOW)
            _enable_nocache(c._blk_fd)
            _enable_nocache(c._box_fd)
            if (
                os.fstat(c._blk_fd).st_size < lm["n_blocks"] * c._blk_bytes
                or os.fstat(c._box_fd).st_size < lm["n_blocks"] * c._box_bytes
            ):
                raise ValueError(f"Truncated MLA backing file for layer {li}")

            c.offset = int(lm["offset"])
            c.n_sink = int(lm["n_sink"])
            c.hot_start = int(lm["hot_start"])
            c._n_cold = int(lm["n_cold"])
            c._n_blocks = int(lm["n_blocks"])
            c._tail_n = int(lm["tail_n"])

            c.sink_c = mx.array(npz[f"L{li:02d}_sink_c"], dtype=c.dtype)
            c.sink_pe = mx.array(npz[f"L{li:02d}_sink_pe"], dtype=c.dtype)
            c.hot_c = mx.array(npz[f"L{li:02d}_hot_c"], dtype=c.dtype)
            c.hot_pe = mx.array(npz[f"L{li:02d}_hot_pe"], dtype=c.dtype)
            c.hot_pos = mx.array(npz[f"L{li:02d}_hot_pos"], dtype=mx.int32)
            if c._tail_n > 0:
                c._set_tail(
                    c._tail_n,
                    *(npz[f"L{li:02d}_tail_{key}"] for key in ("c", "pe", "cs", "ps", "pos")),
                )
            caches.append(c)
        cleanup.pop_all()
        return caches
