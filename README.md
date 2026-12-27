# HorizonKV MLX Decode

![h0neyb0t — HorizonKV MLX Decode. A teal mechanical bee above a glowing honeycomb horizon.](assets/h0neyb0t-horizonkv.jpg)

A disk-backed KV cache for single-sequence inference with DeepSeek-V2 on Apple
silicon. The model keeps a small window of recent tokens in MLX arrays and reads
selected older tokens from SSD. During decode it attends directly to compressed
latents, avoiding a full projection of the active window for every new token.

This is an independent adaptation of **[HorizonKV by Ash Hart](https://github.com/ashhart/HKV)**.
It focuses on the MLX multi-head latent attention (MLA) path. See
[attribution and provenance](ATTRIBUTION.md) for upstream files, papers, data
and tools.

## Results

We ran each engine twice on an Apple M5 Ultra and reversed the order on the
second pass. Speeds are in tokens per second. Decode KV is the largest sample
for the optimized cache. Both engines found the code constant on every run.

| Context | Upstream HKV | This package | Decode KV | Passkeys (upstream → optimized) |
| ---: | ---: | ---: | ---: | ---: |
| 4K | 23.31–26.72 | **120.54–122.27** | 21.679 MiB | 8/8 → 8/8 |
| 8K | 25.06–25.75 | **118.63–118.66** | 21.705 MiB | 7/8 → 7/8 |
| 16K | 22.41–22.50 | **101.75–107.88** | 21.796 MiB | 6/8 → 7/8 |
| 32K | 19.86–22.10 | **60.53–97.09** | 21.685 MiB | 5/8 → 6/8 |

Both engines use layerwise prefill and the same 4-bit
[DeepSeek-Coder-V2-Lite-Instruct](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx)
model. Throughput measures 128 fixed-token forward passes after three warm-ups.
Retrieval uses eight passkeys and one code constant, each queried after a fresh
session reopen. [Reproduce the comparison](benchmarks/README.md) or inspect
[all measurements](benchmarks/results.json).

**What stays bounded** is the retained KV payload per session. All optimized
runs held 15.715 MiB after prefill and 0 MiB of retained CPU-side cold KV.
The model, prefill activations, temporary reads and OS caches still use memory.
At 32K, the cold block files and index occupied about 545 MiB. Disk use and
prefill cost grow with the prompt.

## Linux session recovery

On Linux, [save and restore a llama.cpp slot](benchmarks/linux-recovery.md)
with a small public model. The walkthrough starts a server, saves a prompt
to disk, replaces the server process and checks how many tokens a different
follow-up reuses. You can also [run the MLX tests on a Linux CPU](benchmarks/linux-recovery.md#run-the-mlx-tests-on-a-linux-cpu)
without downloading model weights.

In a separate 32K Vulkan experiment, the first visible text arrived in **9.40 s**
with recovery, **9.01 s** with a warm slot and **133.51 s** after rebuilding
the prompt. Recovery includes saving and checking the file. These are single
observations with the model loaded. See the [16K and 32K results, including
startup](benchmarks/linux-recovery.md#recovery-benchmark) for the setup and limits.

## Installation

For the MLX model benchmark, use an Apple silicon Mac with a local SSD and
Python 3.12. The synthetic tests use MLX, NumPy and pytest. They run without
model weights or data.

```sh
git clone https://github.com/cr00ster/horizonkv-mlx-decode.git
cd horizonkv-mlx-decode
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Try a saved session

Install the optional model and benchmark dependencies. The first example run
downloads roughly 9 GB of model files from Hugging Face. Allow additional memory
for inference and enough free SSD space for the local cache.

```sh
python -m pip install -e '.[bench]'
python examples/resume.py
```

The [example](examples/resume.py) prefills a short catalog, writes its cache,
closes every layer and resumes with a question. The expected catalog number is
`482719`. The temporary session is removed when the program exits.

To run the 4K benchmark, which also downloads the WikiText-2 test split, use
`python benchmarks/benchmark.py --tokens 4096`. Both scripts accept
`--model` with a path to a local copy of the same MLX model.

## How decode works

1. **Project the query once.** For a bias-free DeepSeek-V2 layer, the decoder
   multiplies the non-rotary query by the key projection, scores the shared latent
   and rotary keys, then applies the value projection to the weighted latent.
   Packed 4-bit weights stay packed. No expanded per-head KV window is retained.
2. **Update one slot.** A circular buffer holds the last 512 tokens plus one
   16-token block of slack. Integer positions track evictions without a host
   readback at each layer. Old rows spill to disk in complete blocks.
3. **Reuse retrieved rows.** The cache stores the first 16 tokens, scans a
   compact block index for older matches and reuses up to 256 retrieved rows
   per layer between refreshes. The benchmark refreshes every 16 decode steps.

Layerwise prefill still computes full causal attention one layer at a time.
The [implementation](src/hkv_mlx_decode/mla.py) contains both the single-token
fast path and the multi-token path for follow-up questions.

## Using the Python API

| Function | Purpose |
| --- | --- |
| `patch_model(model)` | Wrap supported attention layers in place and return the layer count. The tested model has 27. |
| `make_cache(model, disk_dir=path)` | Create one cache per layer. Use a fresh directory on local storage. Omitting `disk_dir` enables an in-memory archive. |
| `prefill(model, ids, caches)` | Process a fresh prompt of shape `(1, T)` and return logits for its last token. |
| `save_session(caches, path)` | Save metadata and hot arrays. Close the original layers before reopening. |
| `load_session(path)` | Reopen the backing files and return caches for the same model and tokenizer. |

Continue with `model(new_ids, cache=caches)` and close each layer with
`cache.close()` in a `finally` block. See the [complete example](examples/resume.py).

**Session files are private and mutable.** Keep the snapshot and the referenced
`.mla.blk` and `.mla.box` files at their original paths. The loader rejects
symlinks to those files. The snapshot alone is insufficient for recovery.
Only open trusted sessions you created. Restrict access to the files, which can
reveal information about prompts, and use a single writer. Trimming or rewriting
a saved prefix can invalidate the snapshot.

## Limitations

- We benchmarked MLX inference on macOS with batch size one and the model
  above. The Linux CPU checks use synthetic inputs. Full-model MLX performance
  on Linux and concurrent serving remain untested.
- Cold rows use int8 quantization and selective retrieval. Older facts can be
  missed. A small passkey test cannot establish general generation quality.
- Refreshes and SSD writes can cause latency spikes. The results compare two
  HorizonKV implementations. A full in-memory cache may decode faster when it fits.
- The zero retained host KV result applies to the measured block-aligned disk
  runs. A partial block after rollback can retain a small CPU buffer.

## License

[MIT](LICENSE). Original HorizonKV copyright © 2026 Ash Hart.
See [ATTRIBUTION.md](ATTRIBUTION.md) for the independent model and dataset terms.
