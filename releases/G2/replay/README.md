# Millet Z Gold 2 | ZR527-MTP1 | Lights Off

The winning profile is labelled **staging** in prefill.log. That label means the staging pipeline is DISABLED. It ran in passes 2 and 5. The profile named gold in the script is the original Gold 1 control.

Keep the Gold 1 configuration in GOLD-1.md with exactly these two experimental runtime values inside the Z container.

    GGML_MOE_HOST_OFFLOAD=0
    GGML_SCHED_PIPELINE=0

Leave LLAMA_QSA_DENSE_PREFILL_UNTIL unset. The image itself is unchanged. Both overrides must reach the container. The original build archive and ABBA script alone do not activate Gold 2.

## Replay

Extract the outer ZIP. The original image ID and production service are required for the controlled test. From the original machine in a quiet text console run

    python3 millet-z-prefill.py staging 2>&1 | tee repeat-staging.log

This compares Gold 1, Gold 2, Gold 2, Gold 1. Use both instead of staging for the original six passes including the separate attention experiment. The script temporarily stops production Millet and restores it on exit. See GOLD-1.md for the runtime requirements and recovery instructions. No production settings have been installed. Source, recipe and logs are included. Local images, model weights and toolchain are external.

## Results

Two Gold 2 passes each scored 95.82 rounded. Six inventory prompts at 5829 tokens gave a median 1699.83 tokens/s versus 1312.69 for Gold 1. All six retrieval checks passed. All 18 recorded Gold 2 response hashes matched their Gold 1 counterparts. The score excludes prefill. These results apply to this workload and hardware. They do not establish general quality or the exact cost of individual GPU operations.
