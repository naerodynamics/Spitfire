# Spitfire G2 · Gold II

G2 pairs Millet Z ZR527-MTP1 with the Gold II runtime. The server alone does not activate the profile. The controller sets both `GGML_MOE_HOST_OFFLOAD=0` and `GGML_SCHED_PIPELINE=0` and leaves the dense prefill override unset. See [profiles.json](profiles.json) for the preferred command lines.

| Mode | Preferred CPU expert layers | Startup reserve |
|---|---:|---:|
| code | 26 | 5 GiB |
| peer | 21 | 3 GiB |
| lights | 12 | 1 GiB |

The standalone controller may change placement to meet its reserve. All modes use a 32,768-token context, F16 K and V, fixed MTP depth 3 and six threads. The historical 11-layer record was a separate test.

## Use on the original host

From the repository root, use Python 3.12+, Git and rootless Podman. Verify runs offline. The optional build requires an existing native toolchain image in [BASES](engine/__main__.py). Probe needs the resulting image. The legacy controller expects an existing Millet stack and the pinned image IDs. Run status before any switch. Restore an active Raphael snapshot through Raphael first.

```sh
python3 releases/G2/engine verify
python3 releases/G2/engine build
python3 releases/G2/engine probe
python3 releases/G2/millet-gold-modes-v2.py status
```

Use `peer` in place of `status` to switch an idle legacy stack, and `restore` to return to its saved predecessor. Do not use both controllers at once. See [port notes](engine/PORT.md), [validation](engine/VALIDATION.md) and [the original replay](replay/README.md). The replay label “staging” means the staging pipeline is disabled. Its original archive checksum file includes the nested ZIP, which is unpacked here as engine/. Use the release manifest for this checkout.
