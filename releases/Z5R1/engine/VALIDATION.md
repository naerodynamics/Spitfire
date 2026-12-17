# MTP1 follow-up

The previous CPU tests lacked an embedded Qwen4 MTP head. A synthetic model made by checks/make-mtp.py from small/qwen4exp-moe.gguf reproduced the old draft 256 versus target 0 startup failure. This is the same failure path as the reported 2048 versus 0. The corrected CPU and gfx1100 HIP servers were rebuilt and linked. Both ran on CPU here. With draft depth three, each served two 32-token requests and each request accepted 11 of 59 drafts. The test used mmap and lazy mode. No RX 7900 XT or real 35B model result is implied. The packaged recipe adds the mtp1 version suffix.

To reproduce, place the original synthetic fixture under small/ and make the source gguf-py and NumPy available. Run checks/make-mtp.py using Python, then run checks/test-mtp.py with the paths of the build directories containing bin/llama-server. Use an available local port 19172.

## Prior validation of the initial Z release

# Millet Z validation record

## What ran

* The original r527 delivery reproduced its published default tree at its original fork point. The port applied to the pinned b13235 source and reversed to the pristine Git tree. No unresolved merge markers or whitespace errors remained.
* The CPU server and HIP-enabled server compiled and linked in Linux x86-64. The HIP build used ROCm 7.2.4 with Clang 22, gfx1100 and all four configured attention pairs. The linked backend contained 230 AMD GPU ELF code objects tagged gfx1100. Relocation checks showed no missing libraries or undefined symbols. The server identified itself as build 13235, commit `6790357d4-zr527`.
* To fit the validation host, the HIP smoke build used reduced optimization on the heavier translation units, C++ at `-O1` and native CPU tuning off. The packaged Release recipe with native CPU tuning on was configured separately against the exported files. It uses Chimera's existing local ROCm toolchain.
* The selected CPU suite passed 18 of 18 tests. The six synthetic architecture cases passed, as did 35 HIP metrics tests and the speculative-mode exclusion check. For each of Qwen4 and Qwen3.5 MoE the recurrent-state test passed and the context suite passed 18 cases. Each skipped one DeepSeek-specific case.
* The HIP-enabled server answered six localhost HTTP completion requests via CPU fallback, then six more with mmap, lazy loading and the per-layer embedding override. Both synthetic Qwen models returned eight tokens per request. Repeated greedy prompts matched.
* The launcher passed nine simulated Podman cases covering both toolchain images, existing images, invalid labels, unexpected versions, missing flags, build failure and a tag appearing mid-build. The offline source operations ran directly against the archive.

## Numerical regression

A first comparison caught a missing checkpoint scale in the Qwen4 host gather. Only 39 of 96 top tokens agreed before the fix. Applying the optional scale once to each reader's output restored agreement without turning off the optimization.

Each case below used the same synthetic GGUF on both sides, a fixed input sequence split across 16 calls, 96 positions and 128 output logits per position. Each comparison used a single CPU thread and no GPU offload. Small floating-point differences remained.

| Fixture | Identical top-token choices | Largest absolute logit difference |
| --- | ---: | ---: |
| Qwen4 MoE | 96 / 96 | 2.98e-8 |
| Qwen3.5 MoE | 96 / 96 | 1.19e-7 |
| Llama dense | 96 / 96 | 2.83e-7 |
| Llama MoE | 96 / 96 | 2.98e-7 |
| Inkling2 MoE | 96 / 96 | 1.45e-6 |
| Qwen4 with absent, unit, negative or zero scale | 384 / 384 | 3.73e-8 |

The direct, scratch, managed, graph and mmap/lazy Qwen4 paths produced byte-identical logits within the port on these fixtures. The comparison files under `checks/` include the model digests and output digests. The hashes record these specific runs and may change with another toolchain.

To repeat the CPU comparison, build both pinned trees with shared libraries and include `test-llama-archs` in the port build. From the extracted archive, run the following with the four source and build paths substituted. The optional scale variants use the port's gguf-py dependencies.

```sh
python3 checks/compare.py STOCK_SOURCE STOCK_BUILD PORT_SOURCE PORT_BUILD --variants
```

## Hardware boundary

This host had no AMD GPU, no Podman service and no production 35B model. The rootless Podman build on Chimera, actual HIP dispatch, MTP acceptance, 32K context, VRAM headroom and throughput remain unverified. These checks establish source integrity, build compatibility here and CPU agreement on small fixtures. They cannot establish a performance gain or GPU numerical equivalence.
