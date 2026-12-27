"""Save a prompt to local storage, reopen its KV cache and ask a question."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from mlx_lm import load

from hkv_mlx_decode import load_session, make_cache, patch_model, prefill, save_session

MODEL = "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx"
REVISION = "5f60ee33ba169428b5bc249b05b5b99f827d2e5e"


def demo(root, model, tokenizer):
    # Make the prefix long enough for at least one complete block on disk.
    text = "A reading room has three tables and a bookshelf. " * 80
    text += "\nThe catalog number for the blue notebook is 482719."
    ids = tokenizer.encode(text)
    caches = make_cache(model, disk_dir=root / "blocks", box_top_blocks=128, top_tokens=512)
    try:
        prefill(model, mx.array([ids], dtype=mx.int32), caches)
        snapshot = save_session(caches, root / "session")
        disk_bytes = sum(c.disk_bytes() for c in caches)
        print(f"Saved {len(ids)} tokens with {disk_bytes / 1024**2:.2f} MiB of cold blocks.")
    finally:
        for cache in caches:
            cache.close()
    del caches

    # The model stays loaded. Continue from the prefix without a second BOS.
    caches = load_session(snapshot)
    try:
        if not all(c.offset == len(ids) for c in caches):
            raise RuntimeError("Restored offsets do not match the prompt")
        question = "\n\nQuestion: What is the catalog number for the blue notebook?\nAnswer: The catalog number is"
        tokens = mx.array([tokenizer.encode(question, add_special_tokens=False)], dtype=mx.int32)
        answer = []
        for _ in range(12):
            logits = model(tokens, cache=caches)
            token = int(mx.argmax(logits[0, -1]).item())
            if token in tokenizer.eos_token_ids:
                break
            answer.append(token)
            tokens = mx.array([[token]], dtype=mx.int32)
        print("Restored answer:", tokenizer.decode(answer).strip().split("\n")[0])
    finally:
        for cache in caches:
            cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=MODEL, help="Local MLX model directory or Hugging Face ID"
    )
    args = parser.parse_args()
    mx.set_cache_limit(128 * 1024**2)
    model, tokenizer = load(args.model, revision=REVISION if args.model == MODEL else None)
    mx.eval(model.parameters())
    if patch_model(model) != 27:
        raise ValueError("Use the 27-layer DeepSeek-Coder-V2-Lite model for this example")
    # Both the snapshot and its block files are removed when the demo exits.
    with TemporaryDirectory() as directory:
        demo(Path(directory).resolve(), model, tokenizer)


if __name__ == "__main__":
    main()
