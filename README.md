# Spitfire

**NAERO · Frozen 16 December 2026 · RX 7900 XT · gfx1100**

Spitfire is the local inference engine behind Millet Z. Two releases preserve the configuration that ran on Chimera, a Ryzen 7 9800X3D with 64 GB DDR5 and a single 20 GB Radeon. Both use the same llama.cpp b13235 source, RDNA Boosts r527 port and MTP1 repair.

| Release | Use | CPU and decoding | Configuration |
|---|---|---|---|
| [G2](releases/G2/README.md) | Gold II reference, Code Assist and Lights Off | Original CPU backend, fixed draft depth 3 | [Profiles](releases/G2/profiles.json) |
| [Z5R1](releases/Z5R1/README.md) | Daily Raphael Peer | GCC 15 Zen 5 CPU backend, adaptive draft depth 1–3 | [Flag reference](releases/Z5R1/Spitfire-Z5R1-Flags.md) |

The target is Qwen4-35B-A3B UD-Q4_K_M in two GGUF shards. F16/F16 describes the key and value caches. The recorded context capacity is 32,768 tokens. The two launchers keep their original internal names.

## Start with verification

Use Linux, Python 3.12+ and Git. Run from the repository root. The first command checks file digests and controller arguments. The second also applies and reverses the patch in temporary source trees. Neither contacts Podman or touches an active service.

```sh
python3 tools/verify.py
python3 tools/verify.py --trees
```

To study the port, run `python3 releases/G2/engine export ./build-tree` with a fresh destination. Original instructions naming a ZIP also work with its extracted engine directory in place of the ZIP.

## Deployment boundary

These are source releases for an existing installation. Read each release guide before using the launchers. The controllers expect specific rootless Podman images, container names, state and model paths. Rebuilt image IDs may differ. G2 requires a pinned native parent. Z5R1 requires the G2 image. Model weights, local images, keys and live state remain on the host. Tests can pause inference. VRAM checks sample usage and can miss spikes.

## Freeze policy

The tags G2 and Z5R1 capture their respective launchers. G2 stands alone. Z5R1 also includes its G2 prerequisite and the optional [Raphael Research 0.2.1 source](integrations/raphael/README.md). Keep release trees unchanged. See [component notices](NOTICE.md).

## Research archive

Read the [retrospective](research/notes/NAERO-Spitfire-Retrospective.md) or browse the [lab index](research/README.md). The [run catalog](research/runs.csv) links the original files to their checksums. Use `python3 tools/results.py` for a tabular extract of console summaries.

| Saved run | CPU expert layers | Lua median | Lua peak | Prefill | Inventory decode |
|---|---:|---:|---:|---:|---:|
| [G2 staging aggregate](research/logs/prefill.log) | 12 | 112.36 | 112.63 | 1,699.83 | 81.72 |
| [G2 Lights Off record](research/logs/eleven-once.log) | 11 | 113.59 | 116.57 | 1,769.44 | 90.08 |
| [Z5 adaptive trial](research/logs/spitfire-120.log) | 12 | 110.33 | 110.91 | 2,680.21 | 77.95 |
| [Z5 Candidate B trial](research/logs/spitfire-120-B.log) | 11 | 111.88 | 114.97 | 2,147.46 | 87.26 |

All rates are tokens per second. These runs used different settings. The 116.57 peak belongs to G2. Neither Z5 trial represents the daily 19-layer Peer profile. Inventory prompts used 5,829 tokens. These measurements establish neither sustained 32K stability nor general code quality.

## Branches

- **main** holds both frozen releases and their research record.
- **develop** holds the paused Z5R2 E01 runner. No hardware result or promotion is recorded.
- **G2** and **Z5R1** are annotated Git tags. To inspect a release without disturbing the working tree, run `git worktree add --detach ../Spitfire-G2 G2`.

No remote is configured. Store future test output under the ignored runs/ directory. Review and sanitize selected records before committing them. New work belongs on develop or a branch based on it.
