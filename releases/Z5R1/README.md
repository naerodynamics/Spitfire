# Spitfire Z5R1 · Raphael Peer

Z5R1 combines the Z5 image with Raphael's Peer configuration. The image inherits the G2 server, base library and gfx1100 HIP backend. GCC 15.2 compiles the CPU backend for Zen 5. The inherited server can still report GNU 13.3. The embedded Z5 nameplate is original.

Read the [flag reference](Spitfire-Z5R1-Flags.md) or [machine-readable profile](Spitfire-Z5R1-Flags.json). Peer requests 19 CPU expert layers, a 2.5 GiB startup reserve, adaptive MTP 1–3, batch 1536, target microbatch 1536, draft microbatch 512, checkpoint step 8192, thinking budget 2048 and F16/F16 at 32K.

## Use on Chimera

From the repository root, verify offline. The optional build needs the exact local G2 parent and downloads pinned compiler packages. Probe checks the image and GPU. See [engine notes](engine/README.md).

```sh
python3 releases/Z5R1/engine verify
python3 releases/Z5R1/engine build
python3 releases/Z5R1/engine probe
python3 releases/Z5R1/Raphael.py status
```

On an existing, idle installation with the expected Millet containers, local bridge keys and models, replace `status` with `doctor` for checks or `peer` to switch. `restore` returns to the saved stack. `recover` handles interrupted transitions. `code` and `lights` deliberately select G2. The editor source is optional. Do not run tests while the bridges have work in flight.

A new machine needs its own validated image identities, models and service setup. The local pins protect Chimera from accidental swaps. Keep those checks intact. No container image exports, API keys, runtime state or model weights are included.
