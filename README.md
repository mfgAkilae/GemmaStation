# Gemma Station

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/mfgakilae)

One file that installs and runs **Gemma 4** on your own GPU with [llama.cpp](https://github.com/ggml-org/llama.cpp):
it downloads the engine and the model, plans how much context fits your card, starts the server and gives you a
dashboard and an OpenAI-compatible API. No Docker, no WSL, no compiler, no admin rights.

![Gemma Station dashboard](docs/dashboard.png)

Gemma Station runs next to [Qwen Station](https://github.com/mfgAkilae/QwenStation) and
[Inkling Station](https://github.com/mfgAkilae/InklingStation): the API listens on port `8002`, the dashboard
on `8012`.

## What it does

| | |
|---|---|
| **Plans a start before it loads** | From the free VRAM it works out the largest context that fits, the KV cache format that holds it and whether the drafter still has room. The Settings window shows that plan for the values you are about to save. Estimate and measured use differ by less than 0.1 GiB on one card ([docs/VRAM.md](docs/VRAM.md)). |
| **Speculative decoding set up for you** | Each model gets the MTP head that belongs to it plus `ngram-mod`. On an RTX 5090 the dense 31B goes from 54 to 99 tok/s in prose and to 166 in code; the 26B-A4B from 235 to 269 and 463 ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)). QAT checkpoints get the QAT head, which the standard head cannot replace. |
| **A KV cache format chosen from measurements** | Auto starts at F16 for the 26B-A4B, 12B and E4B and at 8-bit keys for the dense 31B and 37B, then steps down to 4-bit until the context fits. It never picks FP8, which stops the MTP drafter from working on RTX 50 cards. |
| **16 models in the catalog, and your own** | Official Gemma 4 (31B, 26B-A4B, 12B, E4B), Artemis, Sprinkle Vanilla and Heretic builds, each pinned to a Hugging Face revision and a SHA-256 checksum. Any Gemma 4 GGUF already on your disk is used in place, including LM Studio and Hugging Face cache folders ([MODELS.md](MODELS.md)). |
| **Two cards when one is not enough** | Optional: a model that does not fit the first NVIDIA card is spread over two. Reading the prompt is then about 30 % slower, so it is off by default. |
| **VRAM back when you are not using it** | Optional idle unload after a number of minutes; the next request loads the model again. |
| **Tuning profiles for Gemma 4** | Google defaults, Coding and agents, Creative writing, Direct answers, or your own sampler values. Thinking is a switch with an optional token budget. |
| **Vision, slots and a subagent model** | Image input through the model's projector, up to 4 request slots, and a second model ID (`gemma-4-subagent`) on the same weights for agents that spawn subagents. |
| **Coding agents, only when you ask** | T3 Code, OpenCode, Pi, DeepSeek Harness and VS Code Copilot can be connected in Settings. No agent is on by default. |
| **Updates you can verify** | The app checks GitHub Releases, verifies the download against its `.sha256` file and restarts. The check can be switched off. |

## Measured on an RTX 5090

Tokens per second while decoding, llama.cpp `b12910`, Windows 11. Method and all rows:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model | Drafter | Prose | Code | Code edit |
|---|---|---:|---:|---:|
| Artemis 31B v1.2 Q5_K_S | none | 54 | 54 | 56 |
| Artemis 31B v1.2 Q5_K_S | MTP head | 99 | 166 | 216 |
| Artemis 31B v1.2 Q5_K_S | ngram-mod + MTP head | 93 | 154 | 736 |
| Gemma 4 31B QAT Q4_0 | QAT MTP head | 114 | 205 | 239 |
| Gemma 4 26B-A4B QAT Q4_0 | none | 235 | 240 | 240 |
| Gemma 4 26B-A4B QAT Q4_0 | QAT MTP head, F16 KV | 293 | 478 | 581 |
| Gemma 4 26B-A4B QAT Q4_0 | ngram-mod + QAT MTP head, F16 KV | 290 | 438 | 1,588 |

What a start with Auto settings gets on that card with a browser open (28.3 GiB free): the 26B-A4B runs its full
262,144 tokens on F16 in 21.1 GiB, Artemis 31B Q5_K_S gets 139,264 tokens on NVFP4 in 27.3 GiB.

## Requirements

- **GPU**: an NVIDIA card with 8 GB of VRAM or more and a current driver. 12 GB runs the 12B, 24 GB the 31B at
  Q4, 32 GB the 31B at Q5 or Q6. Other GPUs run through the Vulkan build of llama.cpp.
- **Disk**: 7 to 26 GB per model plus 1 GB for the engine.
- **Windows**: Windows 10 21H2 or Windows 11.
- **Linux**: a current x86_64 distribution. The engine is the official llama.cpp build for Ubuntu.

The NVFP4 KV cache needs an RTX 50 card and the Windows CUDA 13.5 engine that Gemma Station downloads. Everywhere
else it uses Q4_0, which has the same size.

All measurements in this repository were taken on Windows. The Linux build passes the test suite and runs in
mock mode; it has not been benchmarked.

## Install on Windows

1. Download `Gemma-Station-Setup-0.2.0.exe` from the
   [latest release](https://github.com/mfgAkilae/GemmaStation/releases/latest) and run it.
2. Choose a model for your card. The setup
   - looks for Gemma 4 GGUFs you already have and uses them where they are,
   - downloads llama.cpp `b12910` and the missing files, resumes interrupted downloads and checks every file
     against its SHA-256 checksum,
   - installs the app into `%LOCALAPPDATA%\Programs\Gemma Station` with a Start menu entry and an uninstall entry.

To check the installer before you run it, compare it with the `.sha256` file from the release:

```powershell
(Get-FileHash .\Gemma-Station-Setup-0.2.0.exe -Algorithm SHA256).Hash
```

## Install on Linux

1. Download `Gemma-Station-0.2.0-x86_64.AppImage` from the
   [latest release](https://github.com/mfgAkilae/GemmaStation/releases/latest).
2. Make it executable and start it:

   ```sh
   chmod +x Gemma-Station-0.2.0-x86_64.AppImage
   ./Gemma-Station-0.2.0-x86_64.AppImage
   ```

   It installs itself into `~/.local/share/gemma-station/app` with a launcher and a menu entry. On a system
   without FUSE, start it with `--appimage-extract-and-run`.

## Models

[MODELS.md](MODELS.md) lists the catalog, the drafter for each entry and what a start plans on 12, 16, 24 and
32 GB cards. To use a GGUF of your own, add its folder under **Settings, Models**; files are read in place and
never copied. For a model without a drafter on disk, the drafter list offers the matching head as a download.

## Settings

Everything is in the Settings window of the dashboard. It shows what a start will do with the values you set,
before you save them:

![Settings with the start plan](docs/settings.png)

The values that matter most:

| Setting | Default | What it does |
|---|---|---|
| Context | Auto | The largest context that fits the free VRAM, up to the default of the model: 262,144 tokens for most, see [MODELS.md](MODELS.md). |
| KV cache | Auto | The most precise format that holds the context. A format you pick is kept; only a format your engine cannot store is swapped for the stock format of its size, with a note. |
| Drafter | Auto | `ngram-mod` plus the MTP head of the model, 4 draft tokens (6 in the coding profile). |
| Second GPU | off | Spread a model over two NVIDIA cards when it gets less than 32,768 tokens on the first. |
| Idle unload | off | Free the VRAM after N idle minutes. |
| Slots | 1 | Up to 4 concurrent requests that share the context. |
| Vision | off | Load the model's projector for image input. |
| LAN access | off | Bind the API to your network address. Set an API key with it. |

Settings are stored in `%LOCALAPPDATA%\GemmaStation\gemma-station.json` on Windows and in
`~/.local/share/gemma-station/gemma-station.json` on Linux. [gemma-station.example.json](gemma-station.example.json)
shows the keys. If you write the file by hand and list coding agents in it, add `"agents_opt_in": true`:
without that mark Gemma Station treats the list as left over from version 0.1.0 and creates no agent entry.

## Using it from other programs

The API is llama-server's OpenAI-compatible API:

```sh
curl http://127.0.0.1:8002/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "gemma-4",
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

Model IDs are `gemma-4` and, with two or more slots and **Main session first**, `gemma-4-subagent`.

**Coding agents.** Under **Settings, Coding agents** you can connect T3 Code, OpenCode, Pi, DeepSeek Harness and
VS Code Copilot. Gemma Station then adds its own provider entry to that agent's config file and keeps it up to
date with the context you run. It does not touch other entries in the file, it changes no agent config until
you switch an agent on, and the config of an agent you switch off again is left as it is. If OpenCode or Pi
already has a provider named `gemma` that Gemma Station did not create, it reports that and writes nothing.
After an update from 0.1.0, which connected agents on its own, Gemma Station keeps the entries it wrote back
then up to date and adds nothing to any agent config, not even the subagent model, until you choose agents in
Settings. DeepSeek Harness is the exception: its config is a YAML file that Gemma Station edits line by line,
so that file is only written after you chose DeepSeek Harness in Settings. Until then its entry stays as it is.

## Safeguards

- **Verified files**: every catalog file and every engine archive has a pinned SHA-256 checksum. A download
  that does not match is deleted and never loaded or unpacked. A catalog file that was already on your disk is
  checked once before its first start; if it does not match, Gemma Station refuses to load it and leaves the
  file where it is. Your own GGUF files have no pinned checksum and are loaded as they are. One exception: a
  file with the name and size of a catalog file is checked against that file's checksum. If it fails, Gemma
  Station never pairs it with a model on its own (an MTP head or a vision projector next to your model), and
  the settings preview says so. A file you picked yourself is loaded with a warning. Until a file has had its
  check, the settings preview lists it as not checked yet, because the plan can still change.
- **Your files are never replaced or deleted**: a download goes to a new file. If another file with that name
  is in the models folder, or appears there while the download runs, the download stops and tells you which
  file is in the way. An engine folder without a usable llama-server is kept under another name when the
  engine is installed again.
- **No surprise memory use**: a start that does not fit is stopped with a message that names what is using the
  VRAM, instead of running into the system's shared memory.
- **Warnings for known slow paths**: FP8 KV with an MTP head on RTX 50 cards, NVFP4 on a card without it, a
  model without a drafter, layers that ended up on the CPU.
- **Local by default**: the API binds to `127.0.0.1`. Sharing it on the network is a setting, and the
  dashboard warns when it is shared without an API key.
- **Agent configs stay yours**: see above.

## Command line

```sh
Gemma-Station.exe --preset gemma4-26b-a4b-q4xl-24g       # start with a catalog model
gemma-station --model-file /models/any-gemma-4.gguf      # start with a local GGUF
gemma-station --context 65536 --kv-cache q8_0/q4_0       # fixed context and KV format
gemma-station --second-gpu --idle-unload 20
gemma-station --no-window --lan --api-key <key>          # headless, shared on the network
gemma-station --check                                    # installation, GPUs and the start plan as JSON
gemma-station --dry-run                                  # print the llama-server command and exit
gemma-station --list-presets
gemma-station --uninstall
```

`--help` lists every option.

## Building from source

Gemma Station is plain Python 3.10+ with no third-party packages at run time.

```sh
python run-station.py             # run from the checkout
python run-station.py --mock      # the dashboard with a simulated server, no GPU needed
python -m unittest discover -s tests
```

- **Windows**: `.\build-exe.ps1 -Release` runs the tests and builds `dist\Gemma-Station-Setup-<version>.exe`
  and its `.sha256` with PyInstaller.
- **Linux or WSL2**: `python3 build-linux.py` builds `dist/Gemma-Station-<version>-x86_64.AppImage` and its
  `.sha256` from a pinned standalone Python and AppImage runtime. It needs `squashfs-tools`.
- `tools/bench-gemma.py` runs the benchmark workloads against a running server.

## Credits and license

- Gemma Station is released under the [MIT License](LICENSE).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors, MIT License. On Windows with an NVIDIA
  card Gemma Station uses a `b12910` CUDA 13.5 build with the NVFP4 KV cache, published with
  [Inkling Station](https://github.com/mfgAkilae/InklingStation/releases/tag/v0.11.0); elsewhere the official
  release builds.
- Gemma 4 by Google is distributed under the Gemma Terms of Use. The fine-tunes and quantizations in the catalog
  belong to their authors: TheDrummer, bartowski, mradermacher, unsloth, llmfan46 and the ggml-org and Google
  repositories linked in [MODELS.md](MODELS.md). Gemma Station downloads them from Hugging Face and does not
  redistribute them.
