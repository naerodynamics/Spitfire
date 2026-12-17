# Spitfire Z5R1 · Flag reference

**NAERO / Raphael / Millet Z** · Chimera · 16 December 2026

This inventory covers the options explicitly selected in the saved launchers and build recipes. Unused upstream options are outside its scope. No live inspection of Chimera was performed.

## 1. Daily Peer

Run `raphael peer` on the host. Adding `--full` starts Chroma and Odysseus with the same inference settings.

**Server arguments in launch order** · Container context only. The network, mounts and environment are listed below. Running this directly on a host would bind all host interfaces.

```sh
/millet-z/llama-server \
  -m /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --alias Millet \
  --host 0.0.0.0 \
  --port 8080 \
  --device ROCm0 \
  -ngl all \
  --threads 6 \
  --fit off \
  -c 32768 \
  -np 1 \
  --load-mode mmap \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --jinja \
  --flash-attn on \
  --threads-batch 6 \
  --batch-size 1536 \
  --ubatch-size 1536 \
  --cache-type-k f16 \
  --cache-type-v f16 \
  --checkpoint-min-step 8192 \
  --n-cpu-moe 19 \
  --spec-type draft-mtp-adaptive \
  --spec-draft-n-max 3 \
  --spec-draft-n-min-adaptive 1 \
  --spec-draft-n-start 3 \
  --reasoning-budget 2048
```

| Argument | Peer value | Purpose |
|---|---|---|
| `-m` | `/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | First of two UD-Q4_K_M GGUF shards |
| `--alias` | `Millet` | Model name requested by the bridges |
| `--host` | `0.0.0.0` | Listen inside the private container network |
| `--port` | `8080` | Internal inference port |
| `--device` | `ROCm0` | RX 7900 XT · gfx1100 |
| `-ngl` | `all` | Request all GPU layers subject to placement overrides |
| `--threads` | `6` | Generation threads |
| `--fit` | `off` | Disable automatic memory fitting |
| `-c` | `32768` | Context capacity in tokens |
| `-np` | `1` | One parallel slot |
| `--load-mode` | `mmap` | Memory-map model files |
| `--lazy-mode` | `on` | Read eligible tensor rows on demand |
| `-ot` | `per_layer_token_embd=CPU` | Place matching per-layer embeddings on CPU |
| `--jinja` | Present | Enable Jinja templates |
| `--flash-attn` | `on` | Enable Flash Attention |
| `--threads-batch` | `6` | Batch processing threads |
| `--batch-size` | `1536` | Logical token batch |
| `--ubatch-size` | `1536` | Physical target microbatch |
| `--cache-type-k` | `f16` | Key cache precision |
| `--cache-type-v` | `f16` | Value cache precision |
| `--checkpoint-min-step` | `8192` | Minimum token spacing between checkpoints |
| `--n-cpu-moe` | `19` | CPU holds MoE weights of 19 trunk layers |
| `--spec-type` | `draft-mtp-adaptive` | Adaptive multi-token prediction |
| `--spec-draft-n-max` | `3` | Maximum draft depth |
| `--spec-draft-n-min-adaptive` | `1` | Minimum adaptive depth |
| `--spec-draft-n-start` | `3` | Starting depth per generation |
| `--reasoning-budget` | `2048` | Requested thinking budget in tokens |

The GGUF weights are UD-Q4_K_M. F16/F16 refers to the key and value caches. A 32,768-token context is the configured capacity. Benchmark occupancy varies.

## 2. Environment

| Variable | Daily value | Source and effect |
|---|---|---|
| `GGML_MOE_HOST_OFFLOAD` | `0` | Z5 image and launcher. Disables the fork’s relaxed host-expert offload heuristic. CPU experts remain enabled. |
| `GGML_SCHED_PIPELINE` | `0` | Z5 image and launcher. Disables pipelined host-weight staging. |
| `MTP_DRAFT_N_UBATCH` | `512` | Peer launcher. Caps the draft microbatch independently of speculation depth. |
| `LLAMA_HOST_EXPERTS_FROM_END` | `0` | Inherited from Gold II. Places CPU experts in the first N trunk layers. |
| `MOE_EXPERT_CACHE_MIB_TOTAL` | `0` | Inherited from Gold II. Zero explicit expert-cache budget. |
| `LD_LIBRARY_PATH` | `/opt/spitfire-z5:/millet-z:/opt/rocm/lib` | Z5 image. Searches the Zen 5 backend directory first. |

The fork takes the smaller of a positive draft cap and the target microbatch. Zero removes the separate cap.

## 3. Modes and benchmark overrides

| Profile | CPU MoE layers | Logical / target / draft | MTP | Free VRAM floor |
|---|---:|---|---|---|
| Raphael Peer · Z5R1 | 19 | 1536 / 1536 / 512 | Adaptive 1–3, starts at 3 | 2.50 GiB |
| Code Assist · Gold II | 26–28 | Server defaults | Fixed 3 | 5.00 GiB |
| Lights Off · Gold II | 12 | Server defaults | Fixed 3 | 1.00 GiB |
| Operation 120 · Z5 fixed | 12, then 11 if admitted | 1536 / 1536 / 512 | Fixed 3 | 1.00 / 0.75 GiB |
| Operation 120 · Z5 adaptive | 12, then 11 if admitted | 1536 / 1536 / 512 | Adaptive 1–3 | 1.00 / 0.75 GiB |
| Candidate B · Z5 adaptive | 12, then 11 if admitted | 1536 / 768 / 256 | Adaptive 1–3 | 1.00 / 0.75 GiB |

- **Controller** · `raphael lights` runs Gold II. Gold controller modes set `--spec-type draft-mtp --spec-draft-n-max 3` and omit the adaptive minimum and start, explicit batches, batch threads, draft cap, checkpoint spacing and reasoning budget. The Gold benchmark log recorded 2048 / 512 / 512.
- **Z5 dyno** · Relative to Peer, set `--host 127.0.0.1 --verbosity 4`, change `--n-cpu-moe`, omit `--reasoning-budget` and use `--network=none`. Fixed mode uses the Gold speculation flags. Candidate B changes `--ubatch-size 768` and `MTP_DRAFT_N_UBATCH=256`. The model, six threads, logical batch, 32K context and F16/F16 cache stay the same.
- **Admission** · Peer checks for 18.23 GiB free before loading. The dyno requires 1.10 GiB projected free at 12 or 0.80 at 11, with the lower live floors shown above. Sampling can miss spikes. Both original Z5 11-layer trials were skipped. Candidate B ran both.
- **Field v7** · The optional research meter uses `--host 127.0.0.1 --port 8081` behind a relay on 8080. Scout defaults to a 2048 reasoning budget. Normal Peer works without the relay.

## 4. Podman and controller

Peer creation options before the image ID. The controller supplies a session token, expands the home directory and manages rollback.

```text
--name millet4-llama
--network millet4-private
--network-alias millet4-llama
--label local.millet.raphael.master=<session-token>
--label local.millet.raphael.master.mode=peer
--label local.millet.stack=millet-q4-v1
--log-driver=none
--pull=never
--device=/dev/kfd
--device=/dev/dri
--group-add=keep-groups
--security-opt=label=disable
--security-opt=no-new-privileges
--cap-drop=all
--env GGML_MOE_HOST_OFFLOAD=0
--env GGML_SCHED_PIPELINE=0
--env MTP_DRAFT_N_UBATCH=512
-v $HOME/.local/share/millet-q4/models:/models:ro
```

The rootless controller mounts models read-only. SELinux label separation is disabled for this GPU container. The inference port is private. Existing editor bridges publish loopback ports 17012 and 17013.

| Command or option | Effect |
|---|---|
| `raphael`, `raphael status` | Show containers, mode and free VRAM. |
| `raphael doctor` | Check prerequisites and running bridge discovery when available. |
| `raphael peer`, `raphael code`, `raphael lights` | Select a persistent mode. |
| `--bridge both`, `--bridge standard`, `--bridge thinking` | Choose active bridges. Both is the default. Unselected bridges stop. |
| `--full` | Include Odysseus and Chroma in start or stop. |
| `raphael stop` | Stop inference and editor bridges. Auxiliary services also stop if included in the managed full session. |
| `raphael restore`, `raphael recover` | Return to the saved original container states. |
| `raphael field-recover` | Recover an interrupted Field trial. |
| `python3 Raphael.py install` | Install the controller in `~/.local/bin`. |

Each dyno script accepts `probe`, `lights` and `recover`. Use that script for dyno recovery.

## 5. Request settings

| Sender | Request fields |
|---|---|
| Raphael Research 0.2.1 | `model=Millet`, `stream=true`, `temperature=0.1`, `cache_prompt=true`, `max_tokens=4096`, `stream_options.include_usage=true`. Tool definitions are conditional. |
| Thinking · 17013 | The extension requests `reasoning_budget_tokens=2048`. The bridge sets `enable_thinking=true` and `reasoning_effort=high` inside `chat_template_kwargs`. |
| Standard · 17012 | Bridge sets `chat_template_kwargs.enable_thinking=false`. Both bridges cap output at 4096 tokens. |
| Dyno | `temperature=0`, `seed=42`, `cache_prompt=false`, `enable_thinking=false`. Warmup 24, Lua and prose 160 each, inventory 192 output tokens. Three measured repetitions per task. |

The server budget and extension field are separate. Template and server support affect effective reasoning limits. Prompt caching is requested. Reuse depends on the prompt prefix.

## 6. Build recipes

**Base server and HIP backend** · Gold II, b13235, r527 MTP1. Extracted from the build stage of `Millet-Z-MTP1.zip`. Requires patched sources, the build environment and a configured job count.

```sh
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build \
 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
 -DGGML_NATIVE=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_RPC=OFF \
 -DGGML_HIP_RCCL=OFF -DCMAKE_HIP_FLAGS="-mcmodel=large -ftls-model=initial-exec" \
 -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q8_0-f16;bf16-bf16" \
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_COMMIT=6790357d4-zr527-mtp1 -DLLAMA_BUILD_NUMBER=13235 \
cmake --build build --target llama-server --parallel "$JOBS"
```

**Zen 5 CPU backend** · Z5 retains the Gold II server and HIP libraries. The second build targets only `ggml-cpu`. The script requires GCC/G++ 15.2.0 and checks the generated C and C++ flags for `-march=znver5 -mtune=znver5` and `-fopenmp`. The inherited server can still report GNU 13.3.0.

```sh
export CC=x86_64-linux-gnu-gcc-15 CXX=x86_64-linux-gnu-g++-15
cmake -G 'Unix Makefiles' -S . -B build -DCMAKE_BUILD_TYPE=Release \
 -DGGML_NATIVE=ON -DGGML_HIP=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
 -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_RPC=OFF \
 -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMIT=6790357d4-zr527-mtp1 -DLLAMA_BUILD_NUMBER=13235
cmake --build build --target ggml-cpu --parallel "$JOBS"
```

**Local image IDs pinned by the controller**

```text
Gold II  c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606
Z5       ee8cc28e1756adcca75e99ad64067b549e1bc649366c9f5b668b7dd3aaa3ac04
```

## 7. Verify on Chimera

Read the engine arguments without dumping the environment or bridge keys.

```fish
raphael status
podman container inspect millet4-llama --format '{{json .Config.Cmd}}' | python3 -m json.tool
```

**Sources** · `Raphael.py` (daily, command, launch, main), `Spitfire-120.py` and `Spitfire-120-B.py` (measure, trial), both benchmark logs, `Spitfire-Z5R1-Field-v7.py`, `millet-thinking.py`, `millet-vscode-v2.py`, Raphael Research 0.2.1 engine.js, the Gold II Containerfile and Z5 compile.sh / Containerfile. Fork-specific option meanings were checked against common/arg.cpp and the r527 patch.
