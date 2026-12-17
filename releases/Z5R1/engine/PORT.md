# Millet Z • b13235 with RDNA Boosts r527

This is an independent port for Chimera's single RX 7900 XT. The archive includes a clean llama.cpp source snapshot, a standard Git patch, a Containerfile and a Python launcher. Nothing needs to be downloaded by the launcher.

## MTP1 repair

This release isolates concatenated target feature validation to the draft architectures that use it. Qwen4 still checks shared embeddings when borrowing them. The old Z and native tags stay intact.

Run the build below first. Then run `python3 Millet-Z-MTP1.zip smoke` for 16 CPU expert layers. If successful, use `python3 Millet-Z-MTP1.zip lights-off` at a quiet text console for native, MTP1, MTP1, native at 12 CPU expert layers. Both use draft depth 3 and temporarily stop and restore the running millet4-llama service. The temporary GPU containers use the existing read-only model mount and disable SELinux label separation for those containers. No desktop or persistent profile changes are made. VRAM checks sample usage and cannot exclude transient peaks. If interrupted during restoration, use `podman start millet4-llama`.

## Build

Run `python3 Millet-Z-MTP1.zip build` from the download directory. Python 3.12+, Git and rootless Podman are sufficient on the host. The default is four concurrent compile jobs. Append `--jobs 2` to reduce peak host memory.

The launcher reuses Chimera's existing local toolchain image, checks its full image ID, builds the server with networking disabled and checks its version and CLI flags before tagging it. The result is `localhost/millet-lab:b13235-gfx1100-z-r527-mtp1`. A repeat build checks an existing Z image. A conflicting tag stops the build. Neither native tag is replaced. Millet's container, model files and editor stay untouched.

The build context omits Git history. During configuration CMake may print `fatal: not a git repository` from its automatic version probe. The recipe supplies both version fields explicitly and the launcher checks the compiled revision.

| Command after the archive name | Result |
| --- | --- |
| `verify` | Check the source tree, apply the patch, verify the ported tree and reverse it back to the original. Requires only Python and Git. |
| `export ./millet-z` | Write the patched source to a fresh directory under `src/`, together with the build recipe and notices. |
| `probe` | Run a temporary container to check the built image and enumerate the RX 7900 XT. No model is loaded. |

The probe and dyno modes request the GPU devices. It follows Chimera's existing rootless setup with supplementary groups and SELinux label isolation disabled for that single container. It has no host mounts, network or Linux capabilities. The build and version checks need no GPU devices.

## Comparison with the native build

The production recipe retains Release mode, native CPU targeting, HIP for `gfx1100`, the large code model, initial-exec TLS, RCCL off and the four compiled Flash Attention pairs `f16-f16`, `q8_0-q8_0`, `q8_0-f16` and `bf16-bf16`. The image adds two environment defaults to keep placement and cache policy comparable to stock b13235.

| Image environment | Reason |
| --- | --- |
| `LLAMA_HOST_EXPERTS_FROM_END=0` | Keep the first N layers' experts on CPU when using `--n-cpu-moe N`. The fork otherwise selects the last N trunk layers. |
| `MOE_EXPERT_CACHE_MIB_TOTAL=0` | Disable automatic VRAM allocation for the additional expert cache. An explicit `--moe-cache-mib` can override the total. |

These are image defaults. The source retains the fork's settings. No layer count, context length, KV type, draft depth or token rate is baked into the server. Existing benchmark scripts that pin the native image ID continue to select the native image.

## Provenance

| Component | Git revision or tree |
| --- | --- |
| [llama.cpp fork point](https://github.com/ggml-org/llama.cpp/commit/8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b) | `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b` |
| [stew675 RDNA Boosts r527](https://github.com/stew675/llama-cpp-rdna-boosts/tree/4c391996c9b2b7ba72b5c6298fa4fdbb50932e5b) | `4c391996c9b2b7ba72b5c6298fa4fdbb50932e5b` |
| Verified r527 default tree on the fork point | `11718c9d8415fb70fe3b5f7be407e942ecc3f523` |
| [llama.cpp b13235](https://github.com/ggml-org/llama.cpp/commit/6790357d4f99d81e3ead72b4e7f64e33467d6066) | `6790357d4f99d81e3ead72b4e7f64e33467d6066` |
| Pristine b13235 tree | `5c8c25fb0805619d8c973df11d21956c2f15c2f6` |
| Ported tree | `7ffc75689bc6019cf02b90bdccf29bd6e205f2cb` |

The patch is relative to **clean b13235**. It carries the 19 numbered default blocks and temporary block 0300 from the upstream release. Optional block 0100 is excluded. The upstream release manifest is in `upstream/r527-release.json`. For manual use in a clean pinned checkout, run `git apply --check --index /path/to/millet-z-b13235.patch` before applying with `git apply --index`. Compare `git write-tree` with the ported tree above. Keep the notices with any redistribution.

## Port decisions

The three-way merge required manual resolution in 24 files. The patch changes 1,441 paths relative to b13235.

* The scheduler uses b13235's per-split copies and copy flags for r527 expert staging, prefetch and routing lookups. Non-owning views use the underlying buffer for general host transfers.
* The port keeps r527's split fusion dispatcher, Gated DeltaNet implementation and deferred gathers. They replace the conflicting upstream fusion implementation, including its alternate GDN and SSM fusion paths. It retains b13235's RoPE alias check, internal stream joins and the relative-position bias and hyper-connection weight fusions.
* The MMQ dispatch separates gate, tiling and iteration-order arguments. Quantized writes use signed byte packs. Sparse attention keeps the b13235 mask compaction path. The F32 hyper-connection path retains the RDNA implementation and BF16 uses b13235's typed kernels.
* Qwen4 keeps the fork's sparse attention and expert handling alongside the newer QKV projection and PLE validation. Server changes carry checkpoint recycling through eviction and preserve both numeric token arrays and templated chat handling.
* Qwen4 per-layer token embedding scale now runs after every gather path, including resident, memory-mapped and managed host reads. This fixes a discrepancy against the stock graph when a scale tensor is present.
* The port also cleans up a duplicate declaration, an outdated attention query, missing callback initializers and two diagnostic log issues.

See `VALIDATION.md` for test scope. Hardware performance remains unmeasured.

## Licensing

The bundled llama.cpp source and RDNA Boosts remain under their respective licenses in `upstream/LICENSE` and `LICENSE`. The radiance-derived kernels remain under Apache 2.0. Their r527 source is unchanged by this port. The upstream `NOTICE`, `third_party/radiance/LICENSE` and `third_party/radiance/NOTICE` accompany the patch.
