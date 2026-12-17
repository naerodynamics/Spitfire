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
