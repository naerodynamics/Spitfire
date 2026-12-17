# Spitfire Z5 · Chimera edition

    Assistant: Millet Z
    Model: Qwen4 35B A3B
    Engine: Spitfire Z5

Run the archive directly with Python 3.12+ and Git. Use the same rootless Podman account as Gold II. No extraction or system compiler installation is required.

- `python3 Spitfire-Z5.zip label` prints the identity without checking installation.
- `python3 Spitfire-Z5.zip verify` validates the bundled source, patch and build recipe offline.
- `python3 Spitfire-Z5.zip build` checks the pinned local parent, downloads eight SHA-256-pinned Ubuntu toolchain packages into temporary storage and runs a network-disabled Podman build. Default four jobs, adjustable with --jobs 1 through 8. No model load or production restart.
- `python3 Spitfire-Z5.zip probe` checks the new image, runtime libraries and RX 7900 XT without loading weights.
- `python3 Spitfire-Z5.zip smoke` optionally pauses a healthy Gold II Peer session for a 19-layer Z5 check. Close GPU-heavy apps first. Expect one warm-up, one prose, one Lua and one inventory request.
- `python3 Spitfire-Z5.zip bench` optionally runs Gold II, Z5, Z5, Gold II with 19 CPU expert layers, depth 3, 32K, F16/F16 and six threads. The benchmark reports output mismatches. It does not check general model accuracy.
- `python3 Spitfire-Z5.zip export new-directory` exports patched sources and recipe without compiler downloads. The build action stages the packages separately.

The two optional inference tests need the existing model mount and GPU devices. They use isolated, network-disabled containers with a read-only model mount and SELinux label separation disabled for the trial containers. They check for 3 GiB of sampled free VRAM. Sampling can miss brief peaks. Both attempt to restore the same original container in a finally block. Do not switch profiles while testing. After a forced shutdown, check podman ps -a for the exact trial name printed by the launcher. Remove only that temporary trial before starting millet4-llama again if necessary.

The new image is localhost/millet-lab:spitfire-z5. Its parent is the exact local Gold II MTP1 image. Only the ggml-cpu backend is replaced via library search order. The build uses GCC and G++ 15.2.0 with explicit -march=znver5 -mtune=znver5. The server, ggml-base and gfx1100 HIP backend stay byte-identical. The server's --version still reports its original compiler. See /opt/spitfire-z5/flags.make in the image for CPU flags. The active server, VS Code routing and the Millet API alias are unchanged. A successful probe does not select Z5 for production.

The parent must already exist locally. If a compiler download disappears or fails verification, the launcher stops without changing the active image. No performance improvement is assumed. The original port notes in this archive are historical and refer to the older MTP1 launcher.

## Vulkan reconnaissance

Run `python3 Spitfire-Z5.zip vulkan` independently. This inspects the old millet4-llama-original-vulkan configuration and queries its image in ephemeral containers using /dev/dri and label=disable. No weights, service switch or benchmark. The original -ngl 12 specifies GPU layers. It does not mean 12 CPU expert layers. A matched comparison should use the same patched tree and CPU compiler, 19 CPU expert layers, matched F16 caches, and the same prompt lengths. Start with speculation disabled on both backends and test MTP separately after checking actual draft activity.
