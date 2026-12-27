"""Paired HorizonKV decode and retrieval benchmark. See benchmarks/README.md."""

import argparse
import json
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx"
REVISION = "5f60ee33ba169428b5bc249b05b5b99f827d2e5e"
MIB = 1024**2
STEPS = 128
ADJECTIVES = ["silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "obsidian"]
NOUNS = ["falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith"]
MODULES = [
    "auth_service",
    "billing_ledger",
    "cache_router",
    "deploy_agent",
    "event_bus",
    "index_sync",
]


# Adapted from palimpsest/data_mix.py by Ash Hart (MIT). See ATTRIBUTION.md.
def wikitext_documents() -> list[str]:
    """Wikitext-2 raw test split, merged into per-article documents."""
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    docs, current = [], []
    for line in ds["text"]:
        if line.startswith(" = ") and not line.startswith(" = = ") and current:
            docs.append("".join(current))
            current = []
        current.append(line)
    if current:
        docs.append("".join(current))
    return [d for d in docs if len(d) > 2000]


def build_prompt(tokenizer, length):
    """Insert eight records and six code snippets without overlapping them."""
    articles = wikitext_documents()
    random.Random(2026).shuffle(articles)
    prefix = []
    if tokenizer.bos_token_id is not None:
        prefix.append(tokenizer.bos_token_id)
    for article in articles:
        prefix.extend(tokenizer.encode(article, add_special_tokens=False))
        if len(prefix) >= length:
            break
    if len(prefix) < length:
        raise ValueError("Insufficient WikiText content")
    del prefix[length:]
    used = []

    def insert(text, depth):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        start = 128 + int((length - 256) * depth)
        while any(start - 5 < right and start + len(tokens) + 5 > left for left, right in used):
            start += 400
        end = start + len(tokens)
        if end > length:
            raise ValueError("Record would exceed the configured prompt length")
        prefix[start:end] = tokens
        used.append((start, end))

    records = []
    rng = random.Random(2026 + length)
    for i, (adj, noun) in enumerate(zip(ADJECTIVES, NOUNS, strict=True)):
        key = f"{adj}-{noun}-{301 + i}"
        value = str(rng.randint(1000000, 9999999))
        insert(f"\n\nRecord #{i + 1}: The passkey for {key} is {value}.\n\n", (i + 0.5) / 8)
        records.append(
            (
                f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is",
                value,
            )
        )

    rng = random.Random(99 + length)
    code_queries = []
    for i, name in enumerate(MODULES):
        value = str(rng.randint(1000, 9999))
        const = f"{name.upper()}_RETRY_LIMIT"
        insert(
            f"\n\n# ---- file: src/{name}.py ----\nimport os\n\n"
            f"{const} = {value}\n\n"
            f"def {name}_run(payload):\n    for attempt in range({const}):\n"
            "        if payload.get('ok'):\n            return attempt\n    return -1\n"
            f"# ---- end file: src/{name}.py ----\n\n",
            (i + 1) * 0.15,
        )
        code_queries.append(
            (
                f"\n\nQuestion: In the file src/{name}.py, what value is the constant {const} set to?\nAnswer: {const} =",
                value,
            )
        )
    return mx.array([prefix], dtype=mx.int32), records + [code_queries[3]]


@contextmanager
def opened(caches):
    try:
        yield caches
    finally:
        for cache in caches:
            cache.close()


def usage(caches):
    # The upstream counter omits reused pages. The new counter includes both
    # pages and unused capacity. Count the larger of physical and logical KV.
    total = sum(max(c.gpu_kv_bytes(), sum(x.nbytes for x in c.state)) for c in caches)
    return total / MIB, sum(c.host_bytes() for c in caches) / MIB


def decode(model, caches):
    token = mx.array([[42]], dtype=mx.int32)
    for _ in range(3):
        mx.eval(model(token, cache=caches))
    start = perf_counter()
    for _ in range(STEPS):
        mx.eval(model(token, cache=caches))
    return round(STEPS / (perf_counter() - start), 2)


def probe(model, tokenizer, caches, question):
    tokens = mx.array([tokenizer.encode(question, add_special_tokens=False)], dtype=mx.int32)
    output = []
    start = perf_counter()
    for i in range(16):
        logits = model(tokens, cache=caches)
        next_id = int(mx.argmax(logits[0, -1]).item())
        if i == 0:
            first_ms = (perf_counter() - start) * 1000
        if next_id in tokenizer.eos_token_ids:
            break
        output.append(next_id)
        tokens = mx.array([[next_id]], dtype=mx.int32)
    return tokenizer.decode(output), round(first_ms, 1)


def run(mla, args, root):
    mx.set_cache_limit(128 * MIB)
    model, tokenizer = load(args.model, revision=REVISION if args.model == MODEL else None)
    mx.eval(model.parameters())
    if mla.patch_mla_with_horizonkv(model) != 27:
        raise ValueError("This benchmark requires the 27-layer DeepSeek-Coder-V2-Lite model")
    prompt, queries = build_prompt(tokenizer, args.tokens)
    stats = {"engine": args.engine, "prompt_tokens": int(prompt.shape[1])}
    mx.clear_cache()
    mx.reset_peak_memory()
    with opened(
        mla.make_mla_horizonkv_cache(
            model,
            disk_dir=root / "blocks",
            hot_window=512,
            refresh_interval=16,
            box_top_blocks=128,
            top_tokens=512,
            k_per_query=32,
        )
    ) as caches:
        start = perf_counter()
        mla.prefill_mla_layerwise_l4(model, prompt, caches, q_chunk=1024)
        stats["prefill_s"] = round(perf_counter() - start, 3)
        kv, host = usage(caches)
        stats["prefill_kv_mib"] = round(kv, 3)
        stats["disk_mib"] = round(sum(c.disk_bytes() for c in caches) / MIB, 2)
        start = perf_counter()
        snapshot = mla.save_mla_session(caches, root / "session")
        stats["save_session_ms"] = round((perf_counter() - start) * 1000, 1)
        stats["decode_tok_s_128"] = decode(model, caches)
    del caches

    # Each query reopens the prefix. Only suffix blocks are appended or
    # overwritten. No query can see any previous answer.
    hits = []
    for i, (question, expected) in enumerate(queries):
        start = perf_counter()
        with opened(mla.load_mla_session(snapshot)) as caches:
            mx.eval([c.state for c in caches])
            load_ms = (perf_counter() - start) * 1000
            if any(c.offset != args.tokens for c in caches):
                raise RuntimeError("Session length changed on reload")
            answer, first_ms = probe(model, tokenizer, caches, question)
            hits.append(expected in answer)
            if i == 0:
                stats.update(load_session_ms=round(load_ms, 1), first_token_ms=first_ms)
        del caches
    stats.update(needle_hits=sum(hits[:-1]), needle_total=len(hits) - 1, code_lookup_hit=hits[-1])

    # Repeat the same workload to sample memory outside the throughput loop.
    with opened(mla.load_mla_session(snapshot)) as caches:
        token = mx.array([[42]], dtype=mx.int32)
        for _ in range(STEPS + 3):
            mx.eval(model(token, cache=caches))
            gpu_now, host_now = usage(caches)
            kv, host = max(kv, gpu_now), max(host, host_now)
    stats.update(
        gpu_kv_mib=round(kv, 3),
        l4_host_mib=round(host, 3),
        peak_gpu_mib_total=round(mx.get_peak_memory() / MIB, 1),
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=MODEL, help="MLX model directory or Hugging Face model ID"
    )
    parser.add_argument("--engine", choices=("optimized", "upstream"), default="optimized")
    parser.add_argument("--tokens", type=int, default=4096, choices=(4096, 8192, 16384, 32768))
    parser.add_argument("--output", type=Path, help="Optional JSON file for aggregate metrics")
    args = parser.parse_args()
    if args.engine == "upstream":
        from horizonkv import mla
    else:
        from hkv_mlx_decode import mla

    with TemporaryDirectory() as directory:
        result = run(mla, args, Path(directory).resolve())
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
