# NAERO naming standard

A name should still make sense after we replace a model, move an assistant to another computer, or change who writes the code.

## Reading a designation

| Field | Question it answers | Example from the frozen system |
|---|---|---|
| Assistant name | Who is helping? | Millet, the programming research peer |
| Foundation model | Which trained model is loaded? | Qwen4-35B-A3B |
| Inference engine | Which customized runtime is serving it? | Spitfire Z5R1 |
| Orchestration class | How should the work be divided? | Raphael |
| Compute node | Where does inference run? | Chimera |
| Operating profile | Which resource settings are active? | Peer Assist |

**Assistant name** is the casual name assigned to a role. Millet kept that name through the transition from Qwen3.6 to Qwen4. Magallan is the proposed name for a repository exploration and context preparation role. An assistant name alone says nothing about the weights or hardware.

**Foundation model** retains the publisher's identifier. For reproducibility, record the exact weight files and quantization separately. In this archive, UD-Q4_K_M identifies the weights and F16/F16 identifies the key and value caches.

## Engine lineage

Write the engine family, a space, the class code and an optional revision suffix. Omit the suffix for the original class release.

| Designation | Class | Revision | Meaning |
|---|---|---|---|
| Spitfire G2 | Gold II | Original | The 2 belongs to the class name. |
| Spitfire Z5 | Zen 5 | Original | Inherits the G2 server and HIP backend and replaces the CPU backend. |
| Spitfire Z5R1 | Zen 5 | 1 | Pairs the Z5 image with the first revised operating configuration. |
| Spitfire Z5R2 | Zen 5 | 2, proposed | Reserved for the paused experiment on develop. |

Only **G2** and **Z5R1** have release tags. The inherited server can report the original compiler even when the Zen 5 CPU plugin is active. Record the [runtime flags](../releases/Z5R1/Spitfire-Z5R1-Flags.md) alongside a benchmark.

## Orchestration class

An orchestration class specifies the workflow, how much work the engineer delegates and the evidence that must survive a handoff. See [Raphael and Ciel](ORCHESTRATION.md).

The name Raphael also appears on the archived controller and editor extension. Those names predate this terminology. Running Raphael Peer selects a resource profile. It does not switch between orchestration classes or activate other agents.
