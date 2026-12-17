# Research archive

The 65 Python scripts are historical snapshots. Some use the same names for temporary services, expect legacy container labels, or assume a pre-Raphael installation. Read the script and its prerequisites before use. Do not batch-execute this directory. A controller restore does not replace the recovery procedure in an interrupted benchmark.

| Investigation | Entry point | Evidence |
|---|---|---|
| Initial placement, MTP, F16, ROCm and native builds | [Millet scripts](scripts/millet/) | [Stock/native](logs/millet-stock-native.log), [cache](logs/kv-matched.log), [F16](logs/f16-final.log) |
| RDNA, expert placement and staging | [Prefill](scripts/millet/millet-z-prefill.py) | [ABBA](logs/z-abba.log), [offload](logs/offload.log), [prefill](logs/prefill.log) |
| Lights Off | [Eleven](scripts/millet/millet-z-eleven.py) | [Record](logs/eleven-once.log) |
| Vulkan backend | [Vulkan scripts](scripts/vulkan/) | [KV](logs/vulkan-kv-abba.log), [prefill](logs/vulkan-prefill.log) |
| Z5 sweep | [Sweep](scripts/spitfire/Spitfire-Z5-Sweep.py) | [Sweep](logs/z5-sweep.log), [prefill](logs/z5-prefill-abba.log) |
| Prompt reuse, checkpoints, field telemetry | [Raphael experiments](scripts/raphael/) | [Repeated prompts](logs/raphael-abccba.log), [checkpoints](logs/raphael-checkpoint-abba.log) |
| Operation 120 | [Original](scripts/spitfire/Spitfire-120.py), [B](scripts/spitfire/Spitfire-120-B.py) | [Original](logs/spitfire-120.log), [B](logs/spitfire-120-B.log) |

## Reading the data

- [runs.csv](runs.csv) indexes all 62 saved run files and seven early transcript extracts. The .lo files preserve their original filenames. Empty, failed and overlapping captures can occur. File counts do not imply that many independent experiments.
- [early](early/) contains selected speed and VRAM lines with original line numbers. Terminal prompts, account setup and unrelated output were excluded. Credential setup transcripts, private conversations, caches and unrelated project files were omitted.
- [logs](logs/) keeps raw benchmarks and field timing events. The latter can overlap across snapshots. Preserve prompt length, CPU placement, context, backend, cache settings and warmup order when comparing results.
- The results extractor emits matching summary lines including repeated aggregates. Use the file and line to inspect the containing run. The balanced score is the geometric mean of Lua and inventory decode when retrieval succeeds. Prefill is separate.
- No scripts were run on Chimera during this freeze. Plans in [the course](notes/Spitfire-Mk-II.md) and [the research notebook](notes/NAERO-MILLET-ATHENA.md) describe the project at the time of writing.
