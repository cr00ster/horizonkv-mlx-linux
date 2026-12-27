# Reproduce the comparison

These instructions cover the Apple silicon MLX benchmark. For Linux, see
[Save and restore a llama.cpp slot](linux-recovery.md), which includes a
standalone walkthrough and separate recovery timings.

The two engines run the same Python driver with the same model and prompt.
Each process loads one model, performs full layerwise prefill, saves a session
and measures decode. It then closes the cache and reopens the saved prefix
for each independent retrieval question.

## Running both engines

From the repository root, follow the [installation instructions](../README.md#installation).
For the reference run, use a clean checkout of [Ash Hart's HKV](https://github.com/ashhart/HKV)
at the pinned commit. The upstream engine imports `horizonkv.mla` from that checkout.
The optimized engine imports `hkv_mlx_decode.mla` from this package.

```sh
(
set -e
upstream=$(mktemp -d)
git clone --quiet https://github.com/ashhart/HKV.git "$upstream/HKV"
git -C "$upstream/HKV" checkout --quiet --detach 29b30469a6405ccbc18466fe9efe968bd89a033c

mkdir -p results
for run in 1 2; do
    if [ "$run" = 1 ]; then
        set -- upstream optimized
    else
        set -- optimized upstream
    fi
    for size in 4096 8192 16384 32768; do
        for engine in "$@"; do
            PYTHONPATH="$upstream/HKV" python benchmarks/benchmark.py \
                --engine "$engine" --tokens "$size" \
                --output "results/$run-$engine-$size.json"
        done
    done
done
)
```

On first use, the driver downloads the model and WikiText via Hugging Face.
To use local weights, add `--model models/dsv2lite` to the command. With both
artifacts cached, `HF_HUB_OFFLINE=1` disables Hub network access. Use a private
temporary directory on a local SSD. Setting `TMPDIR` chooses the volume.

### Reference environment

- Apple M5 Ultra, macOS 27.2, internal SSD, batch size one, Python 3.12.16.
- MLX and MLX Metal 0.33.0, MLX LM 0.32.2, NumPy 2.5.5, Transformers 5.27.1,
  Datasets 5.2.0, Hugging Face Hub 2.8.0.
- [MLX Community model](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx/tree/5f60ee33ba169428b5bc249b05b5b99f827d2e5e)
  revision `5f60ee33ba169428b5bc249b05b5b99f827d2e5e` and
  [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)
  revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The script pins both
  revisions when using the default model ID. Pass a local model directory to
  use an existing snapshot.

## What the driver measures

| JSON field | Definition |
| --- | --- |
| `prompt_tokens` | Length after inserting records and code into shuffled WikiText-2 test articles. |
| `prefill_s` | Wall time for layerwise causal prefill, excluding model and dataset loading. |
| `decode_tok_s_128` | Three warm-up steps followed by 128 timed forwards with fixed token ID 42 and one `mx.eval` per step. Includes cache updates, spills and refreshes. Excludes generation and detokenization. |
| `prefill_kv_mib` | Retained KV immediately after prefill across all 27 layers. |
| `gpu_kv_mib` | Largest retained KV sample after prefill or during a separate 131-step replay. The larger of each layer's byte counter and visible state counts reused pages in both engines and allocated ring slack in this package. |
| `l4_host_mib` | Largest retained CPU-side cold KV payload at those samples. Excludes I/O buffers, OS caches and other process memory. |
| `disk_mib` | Block and index bytes after prefill. Excludes the session metadata and saved array file. |
| `peak_gpu_mib_total` | Peak allocated memory reported by MLX since just before prefill, including loaded weights, transient activations and all benchmark phases. |
| `save_session_ms` | Time to write the hot state and metadata. Cold files are already on disk. |
| `load_session_ms` | First reopen of all layer files and evaluation of restored state. The model stays resident and OS caches are left intact. |
| `first_token_ms` | From submission of the first resumed question to greedy selection of its first answer token. Excludes reopening and tokenization. |
| `needle_hits`, `needle_total`, `code_lookup_hit` | Substring matches for eight seven-digit values and one four-digit constant among six synthetic files, each from a separately reopened prefix. |

The prompt uses shuffle seed 2026. Numeric values use seeds `2026 + length`
and `99 + length`. Answers stop at EOS or 16 greedy tokens. Each probe appends
only to the saved prefix. The next probe starts from the saved offset.
The script writes aggregate metrics only.

Both engines use 16 sinks, a 512-token hot window, 16-token blocks, 128 candidate
blocks, 512 target tokens, 32 candidates per query, a 16-step refresh interval
and prefill chunks of 1,024 queries. The MLX allocator cache limit is 128 MiB.
The limit applies only to cached allocations.

## Interpretation

[Reference results](results.json) contain two paired runs per length.
Run 1 starts with upstream and run 2 reverses the order. The headline table
shows the minimum and maximum rates and the largest retained KV sample.
These measurements precede the addition of metadata and file-size checks on
reopen. Those checks run outside the timed decode loop and can affect reload time.
Storage latency, other processes, model revisions and MLX versions can move the rates.
A fixed-token forward loop measures decode cost. Application latency also includes
sampling, streaming, tokenization and prompt processing. Nine short retrieval
questions provide a regression check only.
