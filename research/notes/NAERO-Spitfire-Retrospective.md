# How a Starbound mod led us to 116.57 tokens per second

**NAERO Research Division · December 14–15, 2026 · Millet Z Spitfire**

We wanted a local programming assistant to help us understand a Lua function. Two days later, we had ported a set of experimental Radeon optimizations to llama.cpp, built a benchmark harness, and disconnected a second monitor to squeeze one more run out of a 20 GB GPU.

On a Radeon RX 7900 XT and Ryzen 7 9800X3D, our final run reached **116.57 tokens/s peak and 113.59 tokens/s median** across three 160-token Lua generations. On our everyday desktop, we measured **88.34 tokens/s median** on the same coding task, with about 3.34 GiB of sampled VRAM headroom.

The finding that shaped our next project came from watching the assistant work. Millet could spend 12 minutes finding the right source files for a question she could answer in seconds once she had the evidence.

## Day one — Interviewing a local researcher

### The Lua problem

Our Starbound mod adds diminishing returns to two stats in Project 45. The goal is to keep upgrades useful while preserving the differences between tiers. We wanted to understand exactly what happened to a value before and after our wrapper handed control back to the original item builder.

Below a threshold called the knee, the compression function leaves the input unchanged. Above it, the output approaches a ceiling.

```text
f(x, k, w) = x                              when x <= k
           = k + w * (x - k) / (w + x - k)  when x > k
```

Here, `x` is the raw value, `k` is the knee, and `w` is the positive distance from the knee to the ceiling. The damage curve scales both the knee and width with the original base value.

For any positive multiplier `T`, the function has a useful property called **homogeneity of degree one**.

```text
f(T*x, T*k, T*w) = T*f(x, k, w)
```

Scaling the input, knee, and width together preserves the curve's shape. Scaling only the input generally changes the result. A flat bonus that stays fixed while everything else scales also changes the comparison.

That gave us two separate questions to test.

1. **Can repeated builds weaken the item?** Reconstructing the raw input from the stored modifier record avoids feeding a previously compressed result through the curve again.
2. **Does the original builder preserve the tuned result?** It can recompute damage downstream. We still need to trace which value wins when the builder combines item parameters, configuration, and archetype defaults.

### Giving Millet a desk

Our workstation, Chimera, runs Fedora KDE Kinoite, rootless Podman, and VS Code Dev Containers. We worked through a container DNS failure, connected a local llama.cpp server to VS Code through a bridge, and used the mod as a practical interview for Millet.

We asked her to map the repository, explain the mathematics, review validation, and trace the builder. Three incidents shaped the research workflow.

- **A numerical check caught a false proof.** Millet claimed a compressed value of 283.33 for a curve bounded below 200. Checking the upper bound exposed the error immediately.
- **A confident answer outran the source evidence.** After failed searches, Millet inferred from the README that the original builder only read the tuned stats. A direct inspection later revealed downstream assignments. The precise effect on the final value remains open.
- **The editor exposed more tools than expected.** A request trace showed 48 tools available during a session intended for research. Millet edited a file and requested a terminal run. We later verified that the restricted Millet Scout request contained the intended instructions and five tools.

We wrote a research handoff template around those lessons. Each assignment records the question, the decision it informs, source revision, permitted scope, starting files, and a stopping condition. The researcher cites the evidence, separates observations from inferences, and lists unresolved questions. The developer owns implementation and final approval.

## Day two — The 100 tokens/s challenge

Our previous personal best was 97.25 tokens/s. We wanted another 2.75.

### Test machine and model

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen 7 9800X3D |
| GPU | AMD Radeon RX 7900 XT, 20 GB, gfx1100 |
| System memory | 64 GB DDR5-6000 |
| Runtime | llama.cpp b13235, HIP/ROCm, rootless Podman |
| Custom build | Millet ZR527, based on RDNA Boosts revision 527 |
| Model | Qwen4 35B-A3B, mixture of experts |
| Weight quantization | UD-Q4_K_M |
| Key and value caches | F16 / F16 |
| Context allocation | 32,768 tokens |
| Final runtime settings | Six CPU threads, Flash Attention, one slot, multi-token prediction at draft depth 3 |

The CPU handled part of the expert workload. F16 describes the key and value caches. The model weights were quantized. The 32K figure describes allocated capacity. Our longer test supplied 5,829 prompt tokens.

### How we measured

We ran temporary containers with read-only model mounts, sampled GPU memory, and restored the original inference service after testing. We kept earlier builds available for comparison.

- **Short generation** used a prose explanation and a Lua ring-buffer coding task, each with a 160-token generation budget.
- **Longer prompt** used a workshop inventory with an embedded code. We measured prompt processing (prefill) separately from generation (decode), allowed 192 output tokens, and checked whether the response began with the expected code.
- **Controls** included a warm-up, fixed prompts, seed 42, temperature zero, disabled prompt caching, response hashes, and recorded output lengths. We reversed the test order in matched comparisons to reduce order effects.
- **Balanced score** was the geometric mean of median Lua and longer-prompt decode rates, with successful retrieval required. Prefill was reported separately.

```text
balanced score = sqrt(median Lua tokens/s * median longer-prompt decode tokens/s)
```

The score is a project-specific comparison metric. It excludes prefill latency, code correctness, and the time an agent spends searching files. All throughput figures below are tokens per second unless otherwise indicated.

### 1. Investigating the native build regression

The first native build fell from 78.73 to 72.08 on prose and from 81.03 to 74.56 on Lua. We investigated compiler versions, CPU target detection, build flags, and the upstream source revision.

Matching the source revision changed the picture. Against stock, the matched native build measured **−1.73% on prose and +0.74% on Lua** with matching output hashes and lengths. That gave us a much better baseline for the patch port. It also left the exact cause of the original slowdown unresolved.

### 2. Porting RDNA Boosts

We adapted the RDNA Boosts r527 patch set by stew675 and contributors to our chosen llama.cpp revision. We packaged the source, patch, container build, and launcher, then repaired a compatibility issue in multi-token prediction (MTP) validation.

The first major lead came from disabling an experimental host-offload path with `GGML_MOE_HOST_OFFLOAD=0`. In a 16-CPU-expert-layer smoke test, Lua generation rose from 63.32 to 93.43 and sampled memory use fell from 18.49 to 17.65 GiB. Outputs differed, so we followed up with a controlled comparison.

### 3. Discovering the prefill tradeoff

We ran matched native, Millet Z, Millet Z, matched native in that order. Both configurations used 12 CPU expert layers, F16 caches, and MTP depth 3. The table pools six observations per workload for each configuration.

| Metric | Matched native | Millet Z | Change |
|---|---:|---:|---:|
| Prose median | 94.67 | 110.85 | +17.09% |
| Lua median | 99.62 | 110.00 | +10.42% |
| Longer-prompt decode median | 67.13 | 81.04 | +20.73% |
| Prefill median | 1,718.75 | 1,311.82 | −23.68% |
| Balanced score | 81.77 | 94.42 | +15.46% |

We had broken 100 on the coding task, but reading a large prompt had become slower. Short outputs also differed across builds, so the comparison includes some variation in generated work.

### 4. Recovering prefill performance

We tested scheduler staging and a dense-prefill setting separately. Gold II used these two settings.

```sh
GGML_MOE_HOST_OFFLOAD=0
GGML_SCHED_PIPELINE=0
```

| Metric | Gold | Gold II |
|---|---:|---:|
| Prefill median | 1,312.69 | 1,699.83 |
| Time for 5,829 tokens at median rate | 4.440 s | 3.429 s |
| Lua median | 111.27 | 112.36 |
| Longer-prompt decode median | 80.99 | 81.72 |

Disabling scheduler pipelining improved prefill by **29.49%** relative to Gold. That saved about one second on the inventory prompt and brought prefill close to the matched native baseline. Gold II scored **95.82**.

### 5. Lights Off — The victory lap

For maximum throughput, we cut desktop overhead and disconnected a second monitor. We then compared 12 and 11 CPU expert layers in the same session. Reducing the CPU count moved more of the workload onto the GPU.

| Metric | 12 CPU expert layers | 11 CPU expert layers |
|---|---:|---:|
| Lua peak | 112.67 | **116.57** |
| Lua median | 110.31 | **113.59** |
| Prose median | 110.98 | 113.11 |
| Longer-prompt decode median | 80.33 | 90.08 |
| Prefill median | 1,703.55 | 1,769.44 |
| Draft acceptance | 72.9% | 72.1% |
| Retrieval hits | 3/3 | 3/3 |
| Sampled VRAM used | 18.69 GiB | 19.14 GiB |
| Balanced score | 94.13 | **101.16** |

The three 11-layer Lua results were **113.59, 110.32, and 116.57**. All three returned the same response hash. Longer-prompt decode varied more widely, from 74.06 to 94.75. The 11-layer configuration had about 0.84 GiB of sampled headroom, and sampling can miss brief memory spikes.

We treat this as a personal record from one session. Sustained generation, larger occupied contexts, and independent reproduction remain open tests.

### 6. Back on the desktop

We tested the everyday Peer Assist profile in the order **A → B → C → C → B → A**, pooling six samples per workload. The parked legacy container confirmed that our old Peer profile used 21 CPU expert layers.

| Metric | A · Stock 21 | B · Gold II 21 | C · Gold II 19 |
|---|---:|---:|---:|
| Prose median | 78.34 | 84.82 | 87.93 |
| Lua median | 81.40 | 79.26 | 88.34 |
| Prefill median | 1,217.72 | 1,210.12 | 1,302.01 |
| Longer-prompt decode median | 58.69 | 59.54 | 66.01 |
| Balanced score | 69.12 | 68.70 | 76.36 |
| Sampled VRAM used | 16.06 GiB | 15.73 GiB | 16.64 GiB |
| Retrieval hits | 6/6 | 6/6 | 6/6 |

At 21 layers, Gold II scored **0.61% below stock** while using 0.33 GiB less sampled VRAM. Moving Gold II from 21 to 19 CPU expert layers raised its balanced score **11.16%**. The combined improvement over the original desktop profile was **10.48%**.

Stock 21 and Gold II 19 returned identical Lua hashes across all twelve coding generations. Other outputs differed. A stock 19-layer test would tell us how much of the gain is available without the custom build.

Our daily choice is **Gold II at 19 CPU expert layers**. It leaves about 3.34 GiB of sampled desktop headroom. We kept separate Code Assist, Peer Assist, and Lights Off profiles for different workloads.

## What we would repeat

1. **Pin the baseline.** Record the source revision, image, runtime flags, model, and machine state.
2. **Run a small smoke test.** Check startup, memory, retrieval, and recovery before committing to a long run.
3. **Reverse the order.** Repeat matched trials in both directions and keep the raw measurements.
4. **Inspect the outputs.** Equal token counts can hide different generated work. A matching hash confirms identical output for that test, while correctness needs a separate check.
5. **Measure the whole task.** Track prefill, generation, retrieval, and agent search time separately. A fast decoder can still leave a developer waiting.
6. **Keep a working configuration.** Preserve the original service and test daily use separately from record attempts.

## Where we go next

### Finish the mod

Complete the Lua wrapper, trace downstream builder precedence, and test repeated builds in OpenStarbound. The original project remains the best test of whether the assistant helps us understand and finish our own work.

### Project Athena

Athena is our proposal for coordinating research across two machines. The development workspace stays on Chimera. A MacBook Pro with an M3 Pro and 36 GB of unified memory would prepare context in advance.

| Participant | Proposed responsibility |
|---|---|
| Developer | Set scope, challenge conclusions, write code, and decide what ships |
| Echora | Analyze architecture and mathematics, review assumptions, and verify difficult claims independently |
| M3 Pro researcher | Trace dependencies, prepare source excerpts, and refresh context when files change |
| Millet Z Spitfire | Check the evidence against the live workspace and synthesize the answer in the editor |

A first experiment would give Millet the same source-tracing question twice, once from a cold start and once with a prepared brief. We would compare time to a supported answer, repeated reads, context usage, and factual errors. The handoff template exists. The automated pipeline and dedicated VS Code extension are future work.

### Remaining performance experiments

- Compare stock and Gold II at 19 CPU expert layers.
- Repeat the 11-layer run with longer generations and more context in use.
- Test GCC 15 with explicit Zen 5 targeting while preserving Gold II as the control.
- Chart performance and memory use across expert placements.

## Supporting records

These filenames identify the original project records. This standalone summary does not bundle the logs, source code, or model weights.

| Record | Contents |
|---|---|
| `NAERO-MILLET-ATHENA.md` | Research workflow and proposed architecture |
| `NAERO-Research-Handoff.md` | Independent review template |
| `millet-stock-native.log`, `revision-bench.log` | Initial regression and revision-matched comparison |
| `Millet-Z-MTP1.zip` | Source snapshot, patch, attribution, build, and launcher |
| `offload.log`, `z-abba.log` | Host-offload smoke test and matched native comparison |
| `prefill.log`, `Millet-Z-Gold-2.zip` | Prefill experiments and Gold II package |
| `millet-z-once.py`, `eleven-once.log` | Final 12- and 11-layer Lights Off comparison |
| `millet-gold-modes-v2.py` | Profile management and desktop benchmarking |
| `millet-peer-abc.py`, `peer-abc.log` | Six-pass desktop comparison |

---

We started 2.75 tokens per second short of a personal goal. We ended with a new question. How much of the research can we finish before the developer even asks?

*Soundtrack — Stage Kids, then increasingly appropriate amounts of Eurobeat.*  
*Original Lua function — still waiting.*  
*Accounting department — presumed lost.*
