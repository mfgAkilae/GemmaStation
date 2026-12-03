# Benchmarks

The defaults of Gemma Station come from these measurements. They decide which drafter a model gets, how many
tokens it drafts, which KV cache format Auto starts from and which formats it never picks.

## Method

- **Machine**: RTX 5090 (32 GB) and RTX 3080 Ti (12 GB), Windows 11, llama.cpp `b12910`
  (CUDA 13.5 build with NVFP4 KV cache).
- **Tool**: [`tools/bench-gemma.py`](../tools/bench-gemma.py) against a running server. Speeds are llama-server's
  own per-request timings; *accepted* is the share of drafted tokens the model kept.
- **Workloads**, each the mean of two runs at Gemma 4's sampling defaults (temperature 1.0, top-p 0.95, top-k 64):

  | Workload | What it is |
  |---|---|
  | Prose | The opening scene of a short story, about 350 words, thinking off |
  | Prose + thinking | The same prompt with thinking on |
  | Code | A small Python module written from a description, thinking off |
  | Code edit | A file reprinted with a small change; the best case for a drafter |

- All numbers are tokens per second while decoding unless a column says otherwise. *Reading* is the speed at
  which a new prompt is processed.
- Runs taken on different days differ by up to 10 % in decoding and 20 % in reading, depending on what else
  the desktop was doing. Compare rows inside one table, and treat differences under 5 % as noise.

## Drafters on the dense 31B

Artemis 31B v1.2 Q5_K_S, 65,536 tokens of context, NVFP4 KV cache.

| Drafter | Prose | Prose + thinking | Code | Code edit |
|---|---:|---:|---:|---:|
| None | 54 | 56 | 54 | 56 |
| MTP head, 2 tokens per step | 98 | 106 | 133 | 150 |
| MTP head, 3 tokens | 101 | 118 | 152 | 184 |
| **MTP head, 4 tokens** | **99** | **122** | **166** | **216** |
| MTP head, 6 tokens | 91 | 115 | 168 | 281 |
| MTP head, 8 tokens | 81 | 110 | 171 | 303 |
| ngram-mod | 57 | 58 | 57 | 349 |
| **ngram-mod + MTP head, 4 tokens** | **93** | **131** | **154** | **736** |
| ngram-mod + MTP head, 6 tokens | 91 | 121 | 178 | 807 |
| DFlash drafter (32,768 tokens) | 74 | 116 | 192 | 316 |

- An MTP head roughly doubles prose and triples code. It costs 0.5 GiB for the head plus 0.6 GiB per 65,536
  tokens of context.
- More draft tokens help repeated text and hurt prose: at 8 tokens the model keeps 14 % of the drafts in prose
  and 93 % in a code edit.
- ngram-mod drafts from text that already appeared in the conversation. Alone it only helps when text repeats;
  together with an MTP head it lifts a code edit from 216 to 736 tok/s and costs no memory.
- DFlash needs 2.2 GiB more than an MTP head and is slower in prose.

**Defaults**: ngram-mod together with the MTP head, 4 draft tokens, 6 in the *Coding and agents* profile.

## KV cache formats on the dense 31B (RTX 5090)

Artemis 31B v1.2 Q5_K_S with its MTP head, 4 draft tokens, 65,536 tokens of context.

| Keys / values | Prose | Prose + thinking | Code | Code edit | Reading | Accepted (prose to code edit) |
|---|---:|---:|---:|---:|---:|---|
| NVFP4 / NVFP4 | 99 | 122 | 166 | 216 | 2,588 | 31 to 99 % |
| Q4_0 / Q4_0 | 96 | 122 | 161 | 218 | 2,591 | 28 to 100 % |
| Q8_0 / NVFP4 | 99 | 123 | 161 | 219 | 2,466 | 30 to 100 % |
| Q8_0 / Q4_0 | 96 | 120 | 164 | 217 | 2,176 | 29 to 100 % |
| Q8_0 / Q8_0 | 96 | 116 | 152 | 196 | 1,545 | 29 to 99 % |
| F16 / F16 | 96 | 105 | 149 | 188 | 1,652 | 29 to 92 % |
| FP8 / NVFP4 | 58 | 58 | 55 | 63 | 2,486 | 5 to 10 % |
| FP8 / FP8 | 68 | 75 | 81 | 136 | 2,431 | 11 to 48 % |
| IQ4_NL / IQ4_NL | 22 | 19 | 41 | 35 | 153 | 26 to 99 % |

The same model at 32,768 tokens, where F16 leaves more memory free:

| Keys / values | Prose | Prose + thinking | Code | Code edit | Reading | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| F16 / F16 | 100 | 135 | 174 | 229 | 1,920 | 25.4 GiB |
| Q8_0 / NVFP4 | 92 | 118 | 157 | 212 | 1,991 | 23.7 GiB |
| NVFP4 / NVFP4 | 91 | 118 | 152 | 208 | 2,114 | 23.7 GiB |

- **FP8 breaks the MTP drafter on RTX 50 cards.** With FP8 keys the model keeps 5 to 48 % of the drafts
  instead of 30 to 100 %, and decoding falls to the speed without a drafter. Without a drafter FP8 is
  fine. Auto never picks FP8, and a start with FP8 and an MTP head shows a warning.
- IQ4_NL runs at a quarter of the speed of the other formats.
- The 4-bit formats and Q8_0 keys with 4-bit values decode equally fast. F16 decoded 8 to 15 % faster in the
  32,768-token run and 4 to 13 % slower in the 65,536-token run, read prompts 9 to 36 % slower in both, and
  costs 5 GiB per 65,536 tokens against 2.6 GiB.

**Default**: the dense 31B and 37B start at Q8_0 keys with 4-bit values and step down to 4-bit keys when the
context needs the memory.

## 26B-A4B (RTX 5090)

Gemma 4 26B-A4B QAT Q4_0, 65,536 tokens of context. With a drafter: the QAT MTP head, 4 draft tokens.

| Drafter | Keys / values | Prose | Prose + thinking | Code | Code edit | Reading |
|---|---|---:|---:|---:|---:|---:|
| None | F16 / F16 | 276 | 281 | 282 | 270 | 4,158 |
| None | FP8 / FP8 | 286 | 278 | 285 | 277 | 5,580 |
| None | Q8_0 / Q8_0 | 247 | 246 | 236 | 230 | 3,568 |
| None | NVFP4 / NVFP4 | 233 | 233 | 234 | 231 | 5,517 |
| MTP head | **F16 / F16** | **293** | **349** | **478** | **581** | 5,362 |
| MTP head | Q8_0 / Q8_0 | 271 | 318 | 432 | 528 | 4,502 |
| MTP head | Q8_0 / Q4_0 | 266 | 316 | 427 | 525 | 4,791 |
| MTP head | NVFP4 / NVFP4 | 256 | 311 | 444 | 517 | 5,656 |
| MTP head | FP8 / FP8 | 176 | 204 | 209 | 300 | 5,413 |
| ngram-mod + MTP head | F16 / F16 | 290 | 320 | 438 | 1,588 | 4,778 |
| ngram-mod + MTP head | NVFP4 / NVFP4 | 264 | 302 | 427 | 1,587 | 4,682 |

- F16 is the fastest format to decode here, 8 to 15 % ahead of NVFP4 with the MTP head. The 26B-A4B keeps the
  full context for 5 layers only, so F16 costs 1.3 GiB per 65,536 tokens.
- FP8 breaks the MTP drafter on this model too (12 to 39 % of the drafts kept).

**Default**: the 26B-A4B, 12B and E4B start at F16 and step down only when the context does not fit.

## QAT checkpoints need the QAT head

32,768 tokens of context, NVFP4 KV cache, 4 draft tokens.

| Model | Drafter | Prose | Prose + thinking | Code | Code edit | Accepted |
|---|---|---:|---:|---:|---:|---|
| Gemma 4 31B QAT Q4_0 | None | 68 | 68 | 68 | 68 | |
| Gemma 4 31B QAT Q4_0 | Standard 31B head | 82 | 89 | 97 | 102 | 15 to 26 % |
| Gemma 4 31B QAT Q4_0 | **QAT 31B head** | **114** | **159** | **205** | **239** | 32 to 99 % |
| Gemma 4 26B-A4B QAT Q4_0 | None | 235 | 240 | 240 | 240 | |
| Gemma 4 26B-A4B QAT Q4_0 | Standard 26B-A4B head | 227 | 246 | 344 | 452 | 23 to 84 % |
| Gemma 4 26B-A4B QAT Q4_0 | **QAT 26B-A4B head** | **269** | **328** | **463** | **552** | 32 to 99 % |
| Artemis 31B v1.2 Q5_K_S (not QAT) | QAT 31B head | 74 | 91 | 126 | 181 | 17 to 80 % |
| Artemis 31B v1.2 Q5_K_S (not QAT) | Standard 31B head | 91 | 122 | 168 | 216 | 26 to 99 % |

The two head files differ by 18,816 bytes and are not interchangeable. Gemma Station reads from the GGUF
whether a model is a QAT checkpoint and pairs the matching head.

## One head for the fine-tunes

The standard 31B head against the Artemis head on other 31B fine-tunes and a 37B merge. 32,768 tokens
(Spectre: 16,384), NVFP4 KV cache.

| Model | No drafter | Standard 31B head (prose / code edit) | Artemis head (prose / code edit) |
|---|---:|---:|---:|
| Sprinkle Vanilla 31B IQ4_XS | 69 | 122 / 257 | 109 / 256 |
| Gemma 4 31B Heretic Q4_K_M | 65 | 114 / 226 | 100 / 225 |
| Spectre 37B v1b Q4_K_M | 54 | 84 / 194 | 81 / 196 |
| Artemis 31B v1.2 Q5_K_S | 54 | 91 / 216 | 99 / 216 (at 65,536 tokens) |

The standard head works on every 31B fine-tune tested and on the 37B merge. Artemis gets its own head, the
others the standard one.

## RTX 3080 Ti

Gemma 4 12B Q4_K_M, 32,768 tokens of context.

| Drafter | Keys / values | Prose | Prose + thinking | Code | Code edit |
|---|---|---:|---:|---:|---:|
| None | Q4_0 / Q4_0 | 79 | | 79 | |
| None | Q8_0 / Q4_0 | 78 | | 78 | |
| None | F16 / F16 | 83 | | 83 | |
| None | FP8 / FP8 | 80 | | 79 | |
| None | NVFP4 / NVFP4 | 42 | | 42 | |
| MTP head | Q8_0 / Q4_0 | 106 | 126 | 175 | 216 |
| MTP head | Q4_0 / Q4_0 | 104 | 120 | 172 | 214 |
| MTP head | Q8_0 / Q8_0 | 100 | 114 | 189 | 217 |
| MTP head | FP8 / FP8 | 104 | 127 | 181 | 229 |
| MTP head | **F16 / F16** | **104** | **134** | **187** | **237** |
| ngram-mod + MTP head | Q8_0 / Q4_0 | 105 | 118 | 185 | 730 |

Gemma 4 E4B Q6_K, 32,768 tokens:

| Drafter | Keys / values | Prose | Prose + thinking | Code | Code edit |
|---|---|---:|---:|---:|---:|
| None | Q8_0 / Q8_0 | 122 | 121 | 122 | 120 |
| MTP head | Q8_0 / Q8_0 | 146 | 155 | 259 | 392 |
| MTP head | FP8 / FP8 | 154 | 164 | 262 | 406 |
| MTP head | F16 / F16 | 152 | 167 | 281 | 424 |

- NVFP4 runs at half speed on a card without native FP4. Gemma Station uses Q4_0 there, which has the same
  size, and warns when NVFP4 is set by hand.
- FP8 works with the MTP head on this card; the problem above is specific to RTX 50 cards.
- F16 is the fastest format on the small models here as well.

## Starts through Gemma Station 0.2.0

Auto settings, a 5,900-token prompt followed by a 220-token answer (code).

| Model | Card | Context and KV cache | Reading | Decoding |
|---|---|---|---:|---:|
| Gemma 4 26B-A4B QAT Q4_0, ngram-mod only | RTX 5090 | 262,144 tokens, F16 | 9,122 | 246 |
| Gemma 4 26B-A4B QAT Q4_0, QAT MTP head | RTX 5090 | 262,144 tokens, F16 | 8,246 | 376 |
| Artemis 31B v1.2 Q5_K_S, MTP head | RTX 5090 | 139,264 tokens, NVFP4 | 3,079 | 166 |
| Spectre 37B v1b Q6_K, MTP head | RTX 5090 + RTX 3080 Ti | 106,496 tokens, NVFP4 | 2,351 | 90 |
| Gemma 4 12B Q4_K_M, ngram-mod only | RTX 3080 Ti | 131,072 tokens, F16 | 2,736 | 77 |

Memory use of these starts is in [VRAM.md](VRAM.md).
