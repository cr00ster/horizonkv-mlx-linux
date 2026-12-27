# Attribution and provenance

## Chris Russell and the h1ve

**[Chris Russell (@cr00ster)](https://github.com/cr00ster) and the h1ve**
developed this independent MLX adaptation and ran the Apple silicon and Linux
benchmarks. Chris Russell maintains the repository.

Our changes include single-token DeepSeek-V2 projections using packed weights,
a circular hot buffer, block-aligned spills, bounded retrieval during decode,
cache accounting and safer session file creation. We also built the
[regression suite](tests/test_decode.py), [resume example](examples/resume.py)
and [paired MLX benchmark](benchmarks/README.md), and documented the
[Linux recovery experiment](benchmarks/linux-recovery.md).

## HorizonKV

**Ash Hart ([@ashhart](https://github.com/ashhart))** created [HorizonKV](https://github.com/ashhart/HKV).
This independent adaptation is based on [HKV commit `29b30469`](https://github.com/ashhart/HKV/tree/29b30469a6405ccbc18466fe9efe968bd89a033c).
The [MIT license](LICENSE) preserves the original copyright notice and permission terms.
Our contributions use the same terms. Upstream authors have not been asked to endorse
these changes or results.

| Distributed file | Origin and scope |
| --- | --- |
| [MLA engine](src/hkv_mlx_decode/mla.py) | Adapted from [`horizonkv/mla.py`](https://github.com/ashhart/HKV/blob/29b30469a6405ccbc18466fe9efe968bd89a033c/horizonkv/mla.py). Hart's work includes the compressed cache, disk block format, bounding box index, span retrieval, attention wrapper, layerwise prefill and session format. |
| [Integration tests](tests/test_integration.py) | Adapted from the two MLA tests in [`tests/test_horizonkv_universal.py`](https://github.com/ashhart/HKV/blob/29b30469a6405ccbc18466fe9efe968bd89a033c/tests/test_horizonkv_universal.py). They call this package's smaller API. |
| [Benchmark](benchmarks/benchmark.py) | The `wikitext_documents` helper comes from [`palimpsest/data_mix.py`](https://github.com/ashhart/HKV/blob/29b30469a6405ccbc18466fe9efe968bd89a033c/palimpsest/data_mix.py). |

## Methods, model and data

- **DeepSeek-AI** introduced multi-head latent attention and the projection absorption
  used here in [DeepSeek-V2](https://arxiv.org/abs/2405.04434). See also
  [DeepSeek-Coder-V2](https://arxiv.org/abs/2406.11931) and the original
  [DeepSeek-Coder-V2-Lite-Instruct model](https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct).
- **MLX Community** provides the [4-bit MLX weights](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx/tree/5f60ee33ba169428b5bc249b05b5b99f827d2e5e)
  uploaded by [mzbac](https://huggingface.co/mzbac). The weights are subject to
  [DeepSeek's model terms](https://github.com/deepseek-ai/DeepSeek-Coder-V2/blob/main/LICENSE-MODEL).
- **Apple ML Research and contributors** maintain [MLX](https://github.com/ml-explore/mlx)
  and [MLX LM](https://github.com/ml-explore/mlx-lm). MLX supplies lazy array operations,
  quantized matrix multiplication and attention. MLX LM supplies the model implementation,
  loader and tokenizer wrapper. Its [KV cache](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py)
  informed the slice-update approach.
- **Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher** introduced
  [WikiText](https://arxiv.org/abs/1609.07843). The benchmark uses the raw WikiText-2
  test split from [Salesforce on Hugging Face](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3).
  The text comes from Wikipedia contributors. See the [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
  for the [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and
  [GFDL](https://www.gnu.org/licenses/fdl-1.3.html) terms.

Model files, tokenizers and corpus text are obtained separately. Their respective terms
apply independently of this repository's license.

## Linux recovery experiment

The [Linux walkthrough](benchmarks/linux-recovery.md) uses the native slot API
from [llama.cpp](https://github.com/ggml-org/llama.cpp), maintained by ggml-org
and contributors, and its [server container](https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md).
[Docker](https://www.docker.com/), [curl](https://curl.se/) and Python run the
example. [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
created SmolLM2-135M-Instruct. [Bartowski](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)
published the Q4_K_M GGUF used in the walkthrough. The example downloads the
model separately. The large-context measurements used a different model.

## Cover artwork

The [Apple Silicon & Linux cover](assets/h0neyb0t-horizonkv-linux.jpg)
updates the [original MLX cover](assets/h0neyb0t-horizonkv.jpg). Both are AI-generated
illustrations based on [h0neyb0t](https://h0neyb0t.com/)'s visual identity and
[teal mechanical bee](https://h0neyb0t.com/bee-teal.webp).

## Software and tools

- [Python](https://www.python.org/) and [NumPy](https://numpy.org/) provide the runtime,
  binary data handling and reference computations.
- Hugging Face [Datasets](https://github.com/huggingface/datasets),
  [Transformers](https://github.com/huggingface/transformers),
  [Tokenizers](https://github.com/huggingface/tokenizers) and
  [Hub](https://github.com/huggingface/huggingface_hub) support the benchmark inputs.
- [setuptools](https://setuptools.pypa.io/), [pip](https://pip.pypa.io/),
  [uv](https://github.com/astral-sh/uv), [pytest](https://pytest.org/) and
  [Ruff](https://github.com/astral-sh/ruff) support packaging, testing and formatting.
- [Gitleaks](https://github.com/gitleaks/gitleaks) checked the public export for secrets.
  [Git](https://git-scm.com/) and [GitHub CLI](https://github.com/cli/cli) were used for version control and publication.
- We used AI assistance for implementation, testing and documentation.
  [OpenCodeReview](https://github.com/alibaba/open-code-review) with
  [DeepSeek](https://www.deepseek.com/) and [Gemma](https://ai.google.dev/gemma)
  models assisted with review. [Ollama](https://github.com/ollama/ollama) ran Gemma.
