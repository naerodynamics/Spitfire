# Chimera / Millet ZR527-MTP1 / Lights Off reference

The reference configuration is the Z arm of millet-z-abba.py. The inner build archive alone does not enable the winning runtime switch. No experimental prefill overrides belong in this profile.

## Reproduction

Extract this outer archive. On the original host, run the following from a quiet console with the normal millet4-llama service healthy. The second command temporarily stops and restores it. If interrupted, check the service and use podman start millet4-llama if needed.

```fish
python3 Millet-Z-MTP1.zip probe
python3 millet-z-abba.py lights-off 2>&1 | tee repeat.log
```

If rebuilding, use python3 Millet-Z-MTP1.zip build with the original local toolchain before the probe. See PORT.md inside that ZIP for prerequisites. The benchmark uses temporary rootless containers with read-only models, networking off and SELinux label separation disabled for the trials. The GPU VRAM guard samples checkpoints and cannot rule out transient peaks.

## Configuration

- RX 7900 XT, gfx1100, Ryzen 7 9800X3D, model Qwen4-35B-A3B-UD-Q4_K_M in two original parts
- llama.cpp 6790357d4-zr527-mtp1, b13235. Tag localhost/millet-lab:b13235-gfx1100-z-r527-mtp1
- Z image c96c9f3a5aec90c7731964f9e3006d8d8d0efc238d85d3b6f6a576b60398e606
- Native comparator a99c122a196b2d3766f85335119de39dee6a9ad0b9f8c39fc198d14f06b73037
- GGML_MOE_HOST_OFFLOAD=0 inside Z. Image defaults LLAMA_HOST_EXPERTS_FROM_END=0 and MOE_EXPERT_CACHE_MIB_TOTAL=0
- 12 CPU expert layers, 6 threads, 32768 context, one slot, F16 K and V, Flash Attention enabled, draft-mtp depth 3, mmap and lazy on, per_layer_token_embd on CPU. The complete flags and prompts are in the benchmark.
- The two smoke logs and millet-z-offload.py are supporting evidence at 16 layers only.

## Matched measurements

Each build has six observations per workload across two passes. Native then Z then Z then native. Median rates in tokens per second.

| Metric | Native | Z |
|---|---:|---:|
| Prose | 94.67 | 110.85 |
| Lua | 99.62 | 110.00 |
| Peak Lua | 101.12 | 112.61 |
| Inventory prefill | 1718.75 | 1311.82 |
| Inventory generation | 67.13 | 81.04 |
| Inventory code hits | 6/6 | 6/6 |
| Sampled peak total GPU memory, GiB | 18.59 | 18.39 |
| Geometric mean of Lua and inventory generation | 81.77 | 94.42 |

The score excludes prefill. Different outputs and draft acceptance affect generation timing. The benchmark does not establish equivalent quality. It measures one uncached inventory prompt family. The 5829-token input takes about 3.39 and 4.44 seconds at the respective median rates.

This is a source, recipe, launcher and evidence archive. The model, binary images, toolchain and system are external. Nothing here switches production. SHA256SUMS covers the enclosed files.
