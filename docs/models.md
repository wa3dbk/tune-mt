# Models and profiles

`--model` is inspected without loading weights: the tool reads `config.json`, or `adapter_config.json` for LoRA
directories. `config.model_type` selects a **profile** that handles the quirks of a model family. A model without a
specific profile uses `generic-causal`, so any Hugging Face chat LLM loadable with `AutoModelForCausalLM` works.

```bash
tune-mt infer --model unsloth/gemma-3-27b-it-unsloth-bnb-4bit --show-profile
```

| profile | `model_type` | handled automatically |
|---|---|---|
| `gemma3` | `gemma3`, `gemma3_text` | multimodal processor → text tokenizer; bf16 autocast in training; 4-bit Unsloth checkpoints decode only with the Unsloth backend (beam search refused); HF class `Gemma3ForConditionalGeneration`, LoRA restricted to the language model |
| `qwen2` | `qwen2` | ChatML template installed when the tokenizer has none |
| `qwen3` | `qwen3` | thinking mode disabled (`enable_thinking=False`) |
| `mistral` | `mistral`, `mistral3` | bf16 autocast in training |
| `generic-causal` | anything else | ChatML fallback; LoRA on `q/k/v/o/gate/up/down_proj` (change with `--lora-targets`) |
| `nllb` | `m2m_100`, `nllb_moe` | FLORES-200 codes, forced target-language token, full or LoRA fine-tuning, beam search by default |

The code paths come from scripts used with Gemma-3-12B-it and 27B-it, Qwen2.5-14B / 32B-Instruct, Qwen3-14B and
Mistral-Small-24B-Instruct-2501, all as Unsloth 4-bit checkpoints such as
`unsloth/gemma-3-27b-it-unsloth-bnb-4bit`, and with NLLB-200 (distilled 600M / 1.3B, 3.3B). The repository's GPU
smoke test (`tests/gpu_smoke.sh`) runs Gemma-3-12B and NLLB-200.

## Backends (LLMs)

- **`unsloth`** is the default when Unsloth is installed and a CUDA GPU is present. It gives fast QLoRA training
  and fast greedy and sampling decoding.
- **`hf`** uses transformers + PEFT + bitsandbytes. It works without Unsloth and is required for beam search.
- Both backends produce standard PEFT adapters.

**Offline use.** Unsloth looks Hub model ids up online even when the model is cached and `HF_HUB_OFFLINE=1` is
set. Without Hub access, download the model once (`huggingface-cli download MODEL --local-dir DIR`) and pass the
directory to `--model`. As a fallback, when `HF_HUB_OFFLINE=1` is set, tune-mt passes Unsloth the cache directory
of a Hub id. Adapter directories are local, so they load offline as long as their base model is available
locally.

**Reproducibility.** Greedy decoding gives byte-identical outputs across runs on the same GPU type. Different GPU
generations, e.g. an RTX 4090 and an RTX 5090, can change a few words in some outputs, through bf16/4-bit
numerics.

## GPU memory (24 GB card, 4-bit LLMs)

| model | training (`--batch-size × --grad-accum`, `--max-length 1536`) | inference batch at `--context-size 20` |
|---|---|---|
| ~27B (Gemma-3-27B) | 2 × 32 | 4 |
| 12–14B | 4 × 16 | 12 |
| NLLB-1.3B full (fp32) | 16 × 1 (`--max-length 128`) | 10 (beam 4) |

When inference runs out of memory, the batch is halved and the attempt retried automatically. In training, a
micro-batch that runs out of memory is skipped. If that happens often, lower `--batch-size` and raise
`--grad-accum`.

## Adding a model family

```python
import tune_mt as tm
from tune_mt.profiles import Profile, register

register(Profile(
    name="phi3", arch="causal", model_types=("phi3",),
    lora_targets=("qkv_proj", "o_proj", "gate_up_proj", "down_proj"),
    train_autocast_bf16=True,
))
```

From the command line, `--profile NAME` forces a registered profile. A YAML file with the same fields can be
loaded with `tune_mt.profiles.load_profile_file(path)`.

## Languages

```bash
tune-mt infer --list-languages            # all 202 FLORES-200 codes with names
tune-mt infer --list-languages arabic     # filter
```

- **LLMs** get a language *name* in the prompt. A FLORES code is turned into its name, and any other text is used
  as is. This lets you name dialects or registers that have no code: "Baghdadi Arabic", "Tunisian Arabic
  (Latin script)".
- **NLLB** needs a code. Common names and aliases are mapped ("Arabic" → `arb_Arab`, "Iraqi Arabic" → `acm_Arab`).
  For other names, pass `--src-code` / `--tgt-code`.
