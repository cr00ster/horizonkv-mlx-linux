# Save and restore a llama.cpp slot on Linux

When another request replaces a long prompt in memory, a server can spend
most of its time reading the prompt again. A saved slot lets llama.cpp load
the state of the earlier request from disk. The next request still supplies
the full prompt. The server reuses the part that matches.

This guide uses [llama.cpp's native slot API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
The [MLX implementation](../README.md) runs on Apple silicon and uses its own
cache format. The two formats are incompatible. No MLX installation is needed
for this walkthrough.

- [Try a small model on Linux](#try-a-small-model-on-linux)
- [Run the MLX tests on a Linux CPU](#run-the-mlx-tests-on-a-linux-cpu)
- [See the separate 16K and 32K Vulkan measurements](#recovery-benchmark)

## Try a small model on Linux

Use a trusted Linux machine with Bash, Docker Engine, curl, `sha256sum` and
Python 3. Run the blocks in order in **one new Bash shell**. Docker must be
available to the current user. The demo uses the CPU, a random loopback port
and a private temporary directory. It does not touch an existing server.

### 1. Download the model and server

The example pins [Bartowski's Q4_K_M conversion](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)
of [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
and the [llama.cpp server image](https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md).
The download is about 101 MiB for the weights plus the container image.

```bash
set -euo pipefail
umask 077
demo=$(mktemp -d)
mkdir "$demo/slots"
model_url='https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf'
curl -fLsS --retry 2 "$model_url" -o "$demo/model.gguf"
printf '%s  %s\n' '2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d' "$demo/model.gguf" | sha256sum -c -
image='ghcr.io/ggml-org/llama.cpp@sha256:39d531ef01cf30b251ab62fcab590bd8476e8a47f03f371ac6b0830859759365'
docker pull "$image"
```

### 2. Start one private slot

The container sees the weights as read-only. The writable slot directory stays
on the host so a new container can open the file. The server listens on all
interfaces inside the container. Docker publishes the port on host loopback.

```bash
start_server() {
    server=$(docker run -d --rm --user "$(id -u):$(id -g)" \
        -p 127.0.0.1::8080 \
        -v "$demo/model.gguf:/model.gguf:ro" -v "$demo/slots:/slots" \
        "$image" -m /model.gguf -c 2048 -np 1 -t 2 \
        --host 0.0.0.0 --port 8080 --slot-save-path /slots)
    base="http://$(docker port "$server" 8080/tcp)"
    for _ in {1..60}; do
        if curl -fs "$base/health" >/dev/null; then return 0; fi
        sleep 1
    done
    docker logs --tail 15 "$server" >&2
    return 1
}

post_json() {
    curl -fsS -H 'Content-Type: application/json' --data-binary "$2" "$base/$1"
}

start_server
```

### 3. Save a prompt

Ask for Japan's capital and save slot zero, the only slot. The helper uses
fixed text and simple country names. Use a JSON encoder for arbitrary user
input.

```bash
prefix="Name the capital city. The capital of Germany is Berlin. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of China is Beijing. The capital of Canada is Ottawa."
ask_capital() {
    post_json completion "{\"id_slot\":0,\"cache_prompt\":true,\"temperature\":0,\"n_predict\":5,\"stop\":[\".\"],\"prompt\":\"$prefix The capital of $1 is\"}"
}

ask_capital Japan > "$demo/first.json"
post_json 'slots/0?action=save' '{"filename":"capitals.bin"}' > "$demo/save.json"
cat "$demo/save.json"
printf '\n'
test -s "$demo/slots/capitals.bin"
```

### 4. Replace the server and ask a different question

Stop only the container created above. Start a fresh one with the same
weights, server build and flags. Restore the slot **before** asking about
the capital of France. The repeated prefix allows llama.cpp to reuse work. A
different question prevents the test from simply repeating the first answer.

```bash
docker stop "$server" >/dev/null
start_server
post_json 'slots/0?action=restore' '{"filename":"capitals.bin"}' > "$demo/restore.json"
ask_capital France > "$demo/followup.json"

python3 - "$demo" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
saved = json.loads((root / "save.json").read_text())
restored = json.loads((root / "restore.json").read_text())
answer = json.loads((root / "followup.json").read_text())
assert saved["n_saved"] == restored["n_restored"] > 0
assert saved["n_written"] == restored["n_read"] == (root / "slots/capitals.bin").stat().st_size
reused = answer["timings"]["cache_n"]
assert reused > 0
print("Restored", restored["n_restored"], "tokens. Reused", reused, "for the new question.")
first = json.loads((root / "first.json").read_text())
print("Japan", first["content"].strip())
print("France", answer["content"].strip())
PY
```

In our Linux x86-64 test, the two containers returned the following results
after the save and restore.

```text
Restored 46 tokens. Reused 43 for the new question.
Japan Tokyo
France Paris
```

Successful restoration and useful reuse are separate checks. Matching byte
and token counts show that the server read the file. A positive
`timings.cache_n` means it reused some of that state while answering the new
question. The small model's completion can vary. Use the counts to verify
the mechanism.

### 5. Clean up

Run this block to stop the second container and remove the demo data.
Docker keeps its downloaded image. If you need to troubleshoot first, keep
the shell open and inspect `docker logs "$server"`.

```bash
docker stop "$server" >/dev/null
rm -f "$demo"/{first,save,restore,followup}.json "$demo/slots/capitals.bin" "$demo/model.gguf"
rmdir "$demo/slots" "$demo"
```

### Applying this to a longer session

- Use the same build, weights, tokenizer, template and context settings for
  both processes. Keep the original transcript. Slot files can contain private
  prompt data and should be as restricted as the transcript itself.
- Give each session its own file. Keep the slot under one caller's control
  during generation and save. If a compatible slot is still warm, use it.
- If a file is missing, damaged or from a different session, start with a
  fresh slot and send the full prompt. Keep administrative endpoints private.
  This walkthrough performs manual saves and restores.

## Run the MLX tests on a Linux CPU

This is a second, independent check. From the root of a fresh checkout on
Linux x86-64 with Python 3.12 and venv support, run the existing tests with
[MLX's CPU backend](https://pypi.org/project/mlx/0.33.0/). Docker and model
weights are unnecessary.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'mlx[cpu]==0.33.0' 'numpy>=2,<3' 'pytest>=8'
PYTHONPATH=src .venv/bin/python -m pytest -q
```

All 15 tests passed on Linux x86-64 without changes to the MLX source.
They cover synthetic attention, cache rollover, retrieval and session
recovery. They do not measure full-model inference on a Linux GPU.
The timings below come from llama.cpp.

## Recovery benchmark

**How close did a restored slot get to a warm one?** At 32K, first visible
text arrived in 9.40 seconds with recovery and 9.01 seconds with a warm slot.
Rebuilding the same prompt took 133.51 seconds. Including one model startup
per path, the comparison was 60.33 seconds versus 184.40 seconds.

These measurements came from a separate experiment on a Ryzen AI Max+ 395
with Radeon 8060S graphics, Vulkan and local NVMe. It used a larger model
with a draft model, one slot and a 131,072-token context limit. The weights
and exact serving build are outside this repository. The small CPU example
above demonstrates the mechanism and will give different timings.

### Time to first visible text

All times are seconds. The first three timings start with a loaded model.
Both recovery columns include the original save, flush, integrity checks,
restore and follow-up inference.

| Context | Rebuild | Warm | Recover | Restart + rebuild | Restart + recover |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 67.27 | 8.38 | 8.81 | 118.17 | 59.74 |
| 32K | 133.51 | 9.01 | 9.40 | 184.40 | 60.33 |

| Context | File size | Tokens saved and restored | Tokens reused | Tokens recomputed |
| ---: | ---: | ---: | ---: | ---: |
| 16K | 68.09 MiB | 16,392 | 14,337 | 2,047 |
| 32K | 118.72 MiB | 32,777 | 30,722 | 2,047 |

### Method and limits

A separate benchmark driver called llama.cpp’s native slot API. It did not
use the MLX attention code or convert an MLX session to a Linux format.
We asked one question about a synthetic repository and saved the slot.
We then asked a different question about the same files in three conditions.
The original process kept its warm slot. A second process restored the saved
state. A third rebuilt the identical follow-up prompt from scratch. Each
condition returned the correct value and source filename at both lengths.

Each path ran **once per length**. The restore and rebuild processes ran
32K before 16K. The OS file cache stayed intact. The restart columns add
each process's measured time to model readiness to each length separately.

These results measure recovery latency. They do not establish faster token
generation or the [MLX cache's memory bounds](../README.md#results).
The benchmark used explicit slot operations. We did not compare against
llama.cpp's experimental automatic disk prompt cache or measure the overhead
of an automated recovery service.

See [attribution](../ATTRIBUTION.md#linux-recovery-experiment) for the tools
and model used in the example.
