# VRAM model

Gemma Station plans a start before it loads anything: how much context fits, which KV format holds it,
whether a second card is needed. The plan is a formula fitted to measured starts of llama.cpp b12910 on an
RTX 5090 (32 GB) and an RTX 3080 Ti (12 GB) under Windows 11. This file lists the formula and the measurements
it is checked against. The same rows are in `tests/test_vram_and_pairing.py`.

## Formula

```
VRAM = weights + drafter + vision projector
     + runtime                      0.21 GiB + 1.41 % of the card's memory
     + sliding-window KV            fixed, small (local attention layers keep 1,024 tokens)
     + context * bytes per token    global-layer KV + one F16 scratch layer + attention mask
```

- **Weights, drafter, projector**: the file sizes. An MTP head adds 0.07 GiB of runtime and, on the dense
  31B, 9,216 bytes per context token. A DFlash drafter adds 1.33 GiB.
- **Runtime** grows with the card: about 0.37 GiB on the 12 GB card and 0.65 GiB on the 32 GB card, for every
  model size.
- **Bytes per token** depend on the model's global attention layers and the KV format; the table is in
  [MODELS.md](../MODELS.md). Gemma 4 keeps the full context only for its global layers, which is why the
  26B-A4B needs a quarter of the dense 31B's cache.
- **Headroom**: on top of the estimate the plan keeps 0.6 GiB free on Windows for the desktop compositor.
  The context is fitted in steps of 8,192 tokens.

## One card: estimate against measurement

Artemis 31B v1.2 Q5_K_S on the RTX 5090. Measured is the memory llama-server held after loading.

| Context | KV cache | Drafter | Measured | Estimate | Difference |
|---:|---|---|---:|---:|---:|
| 8,192 | NVFP4 | none | 22,196 MiB | 22,234 MiB | +38 MiB |
| 32,768 | NVFP4 | none | 22,947 MiB | 22,990 MiB | +43 MiB |
| 131,072 | NVFP4 | none | 25,982 MiB | 26,014 MiB | +32 MiB |
| 65,536 | Q8_0 / Q4_0 | none | 24,743 MiB | 24,788 MiB | +45 MiB |
| 32,768 | F16 | none | 25,446 MiB | 25,437 MiB | -9 MiB |
| 8,192 | NVFP4 | MTP head | 22,830 MiB | 22,869 MiB | +39 MiB |
| 32,768 | NVFP4 | MTP head | 23,794 MiB | 23,841 MiB | +47 MiB |
| 131,072 | NVFP4 | MTP head | 27,698 MiB | 27,729 MiB | +31 MiB |
| 65,536 | Q8_0 / Q4_0 | MTP head | 25,907 MiB | 25,927 MiB | +20 MiB |

## Starts through Gemma Station 0.2.0

Context and KV cache on Auto. The plan chose the context and format; the last columns compare its estimate
with what the server then used.

| Model | Card | Plan | Measured | Estimate | Difference |
|---|---|---|---:|---:|---:|
| Gemma 4 26B-A4B QAT Q4_0, no drafter | RTX 5090 | 262,144 tokens, F16 | 20,582 MiB | 20,576 MiB | -6 MiB |
| Gemma 4 26B-A4B QAT Q4_0, QAT MTP head | RTX 5090 | 262,144 tokens, F16 | 21,643 MiB | 21,600 MiB | -43 MiB |
| Artemis 31B v1.2 Q5_K_S, MTP head | RTX 5090 | 139,264 tokens, NVFP4 | 27,990 MiB | 28,053 MiB | +63 MiB |
| Gemma 4 12B Q4_K_M, no drafter | RTX 3080 Ti | 131,072 tokens, F16 | 10,066 MiB | 10,084 MiB | +18 MiB |

The RTX 5090 had 28.3 GiB free during these runs (a desktop with a browser open held the rest), which is why
the dense 31B got 139,264 tokens and not the 196,608 an empty card allows.

## Two cards

With **Second GPU** on, a model that does not fit the first card is spread over both; llama.cpp places the
layers (`--fit on`, 768 MiB kept free per card). Splitting costs memory: a second runtime, compute buffers on
both cards and 6,144 bytes per context token. Measured on the RTX 5090 plus the RTX 3080 Ti:

| Model | Context | KV cache | Drafter | Measured (both cards) | Estimate | Difference |
|---|---:|---|---|---:|---:|---:|
| Sprinkle Vanilla 31B Q6_K | 65,536 | NVFP4 | none | 28,505 MiB | 28,574 MiB | +69 MiB |
| Sprinkle Vanilla 31B Q6_K | 65,536 | Q8_0 / Q4_0 | none | 29,308 MiB | 29,364 MiB | +56 MiB |
| Sprinkle Vanilla 31B Q6_K | 65,536 | NVFP4 | MTP head | 30,641 MiB | 30,689 MiB | +48 MiB |
| Spectre 37B v1b Q6_K | 32,768 | NVFP4 | none | 31,841 MiB | 31,881 MiB | +40 MiB |
| Spectre 37B v1b Q6_K | 32,768 | Q8_0 / Q4_0 | none | 32,400 MiB | 32,445 MiB | +45 MiB |

A start through Gemma Station with Auto settings: Spectre 37B v1b Q6_K with an MTP head got 106,496 tokens
on NVFP4 and used 25,560 MiB on the RTX 5090 plus 11,466 MiB on the RTX 3080 Ti. For two cards the plan keeps
more in reserve than for one (it asked for 39.7 GiB of the 40.1 GiB free), because llama.cpp decides the
layer split only while loading.

What the second card costs in speed, the same model on one card and on two:

| Sprinkle Vanilla 31B Q6_K | Reading the prompt |
|---|---:|
| RTX 5090 alone, 16,384 tokens | 2,373 tok/s |
| RTX 5090 + RTX 3080 Ti, 65,536 tokens | 1,555 to 1,755 tok/s |

Reading the prompt is about 30 % slower on two cards. For that reason the second card is off by default and
is used only when the model would otherwise get less than 32,768 tokens on the first card.

## Drafter against context

When the drafter's memory is what keeps the context under 32,768 tokens, Gemma Station starts without the
drafter and says so. Decoding is then slower, and a smaller quantization or context brings the drafter back.

## Measuring it yourself

`python run-station.py --check` prints the plan for the selected model and card as JSON, next to the free
memory it was computed from. After a start, compare `needed_gib` minus the 0.6 GiB headroom with the memory
`nvidia-smi` reports for `llama-server`.
