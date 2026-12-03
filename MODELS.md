# Models

Gemma Station ships a catalog of 16 Gemma 4 builds. Each entry names the GGUF, the drafter that
belongs to it and the vision projector, pinned to a Hugging Face revision and a SHA-256 checksum. Any other
Gemma 4 GGUF on your disk works too: add its folder under **Settings, Models** and it appears next to the
catalog, with the context and KV format planned from its header.

All numbers in this file come from the code (`gemma_station/config.py`), which the test suite checks against
the measurements in [docs/VRAM.md](docs/VRAM.md).

## Catalog

### Fine-tunes

| Preset | Model | Weights | Drafter | Vision | Profile | Source |
|---|---|---:|---|---|---|---|
| `artemis-v1.2-q5ks-32g` | Artemis 31B v1.2 · Q5_K_S | 20.5 GiB | Artemis v1.2 MTP head (Q8_0) | yes | Creative writing | [bartowski/TheDrummer_Artemis-31B-v1.2-GGUF](https://huggingface.co/bartowski/TheDrummer_Artemis-31B-v1.2-GGUF) |
| `sprinkle-vanilla-q6k-32g` | Sprinkle Vanilla 31B · Q6_K | 23.5 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Creative writing | [mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF](https://huggingface.co/mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF) |
| `sprinkle-vanilla-iq4xs-24g` | Sprinkle Vanilla 31B · IQ4_XS | 15.7 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Creative writing | [mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF](https://huggingface.co/mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF) |
| `artemis-v1.2-q4km-24g` | Artemis 31B v1.2 · Q4_K_M | 18.2 GiB | Artemis v1.2 MTP head (Q8_0) | yes | Creative writing | [bartowski/TheDrummer_Artemis-31B-v1.2-GGUF](https://huggingface.co/bartowski/TheDrummer_Artemis-31B-v1.2-GGUF) |

### Official Gemma 4

| Preset | Model | Weights | Drafter | Vision | Profile | Source |
|---|---|---:|---|---|---|---|
| `gemma4-31b-q4xl-32g` | Gemma 4 31B · UD-Q4_K_XL | 17.5 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Coding and agents | [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) |
| `gemma4-31b-q5xl-32g` | Gemma 4 31B · UD-Q5_K_XL | 20.4 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Coding and agents | [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) |
| `gemma4-31b-qat-24g` | Gemma 4 31B · Google QAT Q4_0 | 16.4 GiB | Gemma 4 31B QAT MTP head (Q8_0) | yes | Coding and agents | [google/gemma-4-31B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) |
| `gemma4-26b-a4b-q6k-32g` | Gemma 4 26B-A4B · UD-Q6_K_XL | 21.7 GiB | Gemma 4 26B-A4B MTP head (Q8_0) | yes | Coding and agents | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) |
| `gemma4-26b-a4b-q4xl-24g` | Gemma 4 26B-A4B · UD-Q4_K_XL | 15.8 GiB | Gemma 4 26B-A4B MTP head (Q8_0) | yes | Coding and agents | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) |
| `gemma4-26b-a4b-iq3-16g` | Gemma 4 26B-A4B · UD-IQ3_XXS | 10.6 GiB | Gemma 4 26B-A4B MTP head (Q8_0) | yes | Coding and agents | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) |
| `gemma4-12b-q8-16g` | Gemma 4 12B · Q8_0 | 11.8 GiB | Gemma 4 12B MTP head (Q8_0) | yes | Google defaults | [unsloth/gemma-4-12B-it-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-GGUF) |
| `gemma4-12b-q4xl-12g` | Gemma 4 12B · UD-Q4_K_XL | 6.9 GiB | Gemma 4 12B MTP head (Q8_0) | yes | Google defaults | [unsloth/gemma-4-12B-it-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-GGUF) |
| `gemma4-e4b-q8-12g` | Gemma 4 E4B · Q8_0 | 7.6 GiB | Gemma 4 E4B MTP head (Q8_0) | yes | Direct answers (thinking off) | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) |

### Abliterated

| Preset | Model | Weights | Drafter | Vision | Profile | Source |
|---|---|---:|---|---|---|---|
| `heretic-31b-q5km-32g` | Gemma 4 31B Heretic · Q5_K_M | 20.3 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Creative writing | [llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF](https://huggingface.co/llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF) |
| `heretic-31b-q4km-24g` | Gemma 4 31B Heretic · Q4_K_M | 17.4 GiB | Gemma 4 31B MTP head (Q8_0) | yes | Creative writing | [llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF](https://huggingface.co/llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF) |
| `heretic-26b-a4b-q6k-32g` | Gemma 4 26B-A4B Heretic · Q6_K | 21.1 GiB | Gemma 4 26B-A4B MTP head (Q8_0) | yes | Creative writing | [llmfan46/gemma-4-26B-A4B-it-uncensored-heretic-GGUF](https://huggingface.co/llmfan46/gemma-4-26B-A4B-it-uncensored-heretic-GGUF) |

An *MTP head* is a small extra GGUF (0.1 to 0.5 GiB) that predicts several tokens per step; the model checks
them in one pass. Every catalog model starts with its head and with `ngram-mod`, which drafts from text that
already appeared in the conversation and costs no memory.

## What a start plans on an empty card

With **Context** and **KV cache** on Auto, Gemma Station takes the largest context that fits and the most
precise KV format that holds it. The table shows the result for an otherwise empty card, with the drafter on,
vision off and one slot. Free VRAM assumed: 30.4, 22.8, 14.8 and 11.5 GiB.

| Preset | RTX 5090 (32 GB) | RTX 4090 (24 GB) | RTX 5080 (16 GB) | RTX 3080 Ti (12 GB) |
|---|---|---|---|---|
| `artemis-v1.2-q5ks-32g` | 196,608 tokens, NVFP4, 30.2 GiB | does not fit | does not fit | does not fit |
| `sprinkle-vanilla-q6k-32g` | 114,688 tokens, NVFP4, 30.0 GiB | does not fit | does not fit | does not fit |
| `sprinkle-vanilla-iq4xs-24g` | 262,144 tokens, NVFP4, 28.0 GiB | 122,880 tokens, Q4_0, 22.5 GiB | does not fit | does not fit |
| `artemis-v1.2-q4km-24g` | 253,952 tokens, NVFP4, 30.1 GiB | 57,344 tokens, Q4_0, 22.4 GiB | does not fit | does not fit |
| `gemma4-31b-q4xl-32g` | 262,144 tokens, NVFP4, 29.8 GiB | 73,728 tokens, Q4_0, 22.4 GiB | does not fit | does not fit |
| `gemma4-31b-q5xl-32g` | 196,608 tokens, NVFP4, 30.1 GiB | 8,192 tokens, Q4_0, 22.7 GiB | does not fit | does not fit |
| `gemma4-31b-qat-24g` | 262,144 tokens, NVFP4, 28.7 GiB | 106,496 tokens, Q4_0, 22.6 GiB | does not fit | does not fit |
| `gemma4-26b-a4b-q6k-32g` | 262,144 tokens, F16, 29.9 GiB | does not fit | does not fit | does not fit |
| `gemma4-26b-a4b-q4xl-24g` | 262,144 tokens, F16, 23.4 GiB | 262,144 tokens, Q8_0 / Q4_0, 22.1 GiB | does not fit | does not fit |
| `gemma4-26b-a4b-iq3-16g` | 131,072 tokens, F16, 15.4 GiB | 131,072 tokens, F16, 15.3 GiB | 131,072 tokens, Q8_0 / NVFP4, 14.6 GiB | does not fit |
| `gemma4-12b-q8-16g` | 131,072 tokens, F16, 16.3 GiB | 131,072 tokens, F16, 16.2 GiB | 131,072 tokens, NVFP4, 14.8 GiB | does not fit |
| `gemma4-12b-q4xl-12g` | 131,072 tokens, F16, 11.3 GiB | 131,072 tokens, F16, 11.2 GiB | 131,072 tokens, F16, 11.1 GiB | 131,072 tokens, F16, 11.1 GiB |
| `gemma4-e4b-q8-12g` | 131,072 tokens, F16, 8.6 GiB | 131,072 tokens, F16, 8.4 GiB | 131,072 tokens, F16, 8.3 GiB | 131,072 tokens, F16, 8.3 GiB |
| `heretic-31b-q5km-32g` | 196,608 tokens, NVFP4, 30.1 GiB | 8,192 tokens, Q4_0, 22.7 GiB | does not fit | does not fit |
| `heretic-31b-q4km-24g` | 262,144 tokens, NVFP4, 29.7 GiB | 81,920 tokens, Q4_0, 22.6 GiB | does not fit | does not fit |
| `heretic-26b-a4b-q6k-32g` | 262,144 tokens, F16, 29.3 GiB | does not fit | does not fit | does not fit |

The Settings window shows the same plan for your card and its free memory before you start a model,
and `--check` prints it as JSON.

## How Auto picks the KV format

| Models | Auto starts at | Then steps down to |
|---|---|---|
| 26B-A4B, 12B, E4B, E2B | F16 | Q8_0, then Q8_0 keys with 4-bit values, then 4-bit |
| Dense 31B and 37B | Q8_0 keys with 4-bit values | 4-bit keys and values |

The 4-bit format is NVFP4 on RTX 50 cards with the Windows CUDA 13.5 engine and Q4_0 everywhere else; both
take 0.5625 bytes per element. Context comes before KV precision: Auto steps down until the context you asked
for fits. A format you pick yourself is kept; only a format your engine cannot store is swapped for the stock
format of its size (Q4_0 instead of NVFP4, Q8_0 instead of FP8), and the plan says so. FP8 is in every b12910 build, NVFP4
only in the Windows CUDA 13.5 engine. FP8 is never picked automatically, because on RTX 50
cards it stops the MTP drafter from working ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## KV cache cost per context token

Bytes of VRAM per token of context, including the F16 scratch layer and the attention mask at micro-batch 512.

| Model | F16 | Q8_0 | Q8_0 / NVFP4 | NVFP4 | 262,144 tokens at the smallest |
|---|---:|---:|---:|---:|---:|
| 31B dense | 82,944 | 52,736 | 42,496 | 32,256 | 7.9 GiB |
| 37B dense (merges) | 99,328 | 61,440 | 49,152 | 36,864 | 9.0 GiB |
| 26B-A4B | 21,504 | 16,000 | 13,440 | 10,880 | 2.7 GiB |
| 12B | 17,408 | 11,776 | 9,728 | 7,680 | 1.9 GiB |
| E4B | 17,408 | 13,824 | 11,776 | 9,728 | 1.2 GiB (at its 131,072-token limit) |
| E2B | 7,168 | 6,336 | 5,568 | 4,800 | 0.6 GiB (at its 131,072-token limit) |

Q8_0 keys with Q4_0 values cost the same as Q8_0 with NVFP4, and Q4_0 the same as NVFP4.

## Drafters

| Head | For | Size |
|---|---|---:|
| `mtp-Artemis-31B-v1.2-Q8_0.gguf` | Artemis 31B v1.2 | 491 MiB |
| `mtp-gemma-4-31B-it-Q8_0.gguf` | Gemma 4 31B and 31B fine-tunes, 37B merges | 491 MiB |
| `mtp-gemma-4-31B-it-qat-Q8_0.gguf` | Gemma 4 31B QAT checkpoints | 491 MiB |
| `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` | Gemma 4 26B-A4B | 440 MiB |
| `mtp-gemma-4-26B-A4B-it-qat-Q8_0.gguf` | Gemma 4 26B-A4B QAT checkpoints | 440 MiB |
| `mtp-gemma-4-12b-it-Q8_0.gguf` | Gemma 4 12B | 444 MiB |
| `mtp-gemma-4-12B-it-qat-Q8_0.gguf` | Gemma 4 12B QAT checkpoints | 444 MiB |
| `mtp-gemma-4-E4B-it-Q8_0.gguf` | Gemma 4 E4B | 94 MiB |
| `mtp-gemma-4-E4B-it-qat-Q8_0.gguf` | Gemma 4 E4B QAT checkpoints | 94 MiB |

A QAT checkpoint needs the QAT head: with the standard head the 26B-A4B QAT build drafts 23 to 84 % of its
tokens correctly instead of 32 to 99 %, and the 31B QAT build 15 to 26 % instead of 32 to 99 %. Gemma Station
reads the checkpoint type from the GGUF and pairs the right head. For a local model without a head on disk
it offers the download in the drafter list.
