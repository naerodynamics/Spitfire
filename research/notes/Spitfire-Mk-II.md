# Spitfire Mk. II
## Performance engineering from first principles

**NAERO · Independent study · 12 lessons · One original experiment**

Your first research question is why Gold II can process about 1,700 prompt tokens per second while generating about 112 tokens per second on a short Lua task. Your final task is to find where prefill spends time, predict a measurable change, and defend the result. A well-supported negative result earns full credit.

**Start here.** Lesson 1 needs only a pencil or calculator. Allow about 30–45 minutes per study session. Split a lab across evenings when needed. Lessons 2–6 use C++ on the CPU. Lessons 7–8 introduce HIP. Lessons 9–12 return to Spitfire. Use the Mac or a laptop for the early work if convenient. Only the later hardware comparisons need Chimera.

**How we work.** You write the experiments. Before each run, write a prediction and one result that would change your mind. Keep raw measurements. For review, bring your reasoning, the smallest relevant code excerpt, and your results. Ask for a nudge, a targeted experiment, or a worked example from a different problem. Record which ideas you could explain independently.

**The baseline.** Chimera ran llama.cpp b13235 with the r527 port, Qwen4-35B-A3B UD-Q4_K_M, a Radeon RX 7900 XT and Ryzen 7 9800X3D. Gold II used 12 CPU expert layers for this test, six threads, one slot, Flash Attention, F16 key and value caches, MTP draft depth 3 and a 32,768-token allocation. Both GGML_MOE_HOST_OFFLOAD and GGML_SCHED_PIPELINE were set to 0. The inventory prompt occupied 5,829 tokens. The 11-layer record and 19-layer desktop runs belong to separate experiments.

| Gold II reference | Measured rate |
|---|---:|
| Inventory prefill | 1,699.83 tokens/s |
| Inventory generation | 81.72 tokens/s |
| Short Lua generation | 112.36 tokens/s |

**Stretch goal.** Reach 2,000 prompt tokens/s at the same 12-layer settings and workload. Track generation speed, first-token latency, memory and correctness separately. Reproduce a fresh baseline before claiming a gain.

## 01 · Follow a token

**Objective.** Explain which work can happen together and turn benchmark rates into seconds.

Imagine receiving the words “the little engine” and having to continue the sentence. You already know all three input words. You could look up their dictionary entries together. You cannot look up the actual fifth word until someone has chosen the fourth and then the fifth. Real tokenizers divide text into pieces that may be shorter or longer than words. For this exercise, use the counts in the table.

During **prefill**, the model processes known input tokens and builds state for later use. In causal attention, each position can attend only to itself and earlier positions. Within a layer, the allowed relationships can be computed together using a mask. That restriction on information does not force one complete model run for each prompt token. Layers still depend on prior layers, and implementations can divide prompts into smaller batches.

During **decode**, the next token depends on the sequence accepted so far. Ordinary generation extends that sequence step by step. Multi-token prediction can propose several candidates and verify them together. How much work that saves depends on which drafts are accepted. Known prompt positions also let matrix operations reuse loaded weights across many inputs. We will measure a small version of that reuse in Lesson 6.

**Worked example.** A machine reads 900 tokens at 300 tokens/s, then writes 60 tokens at 20 tokens/s. Reading takes 3 seconds and writing takes 3 seconds. Doubling only the reading rate saves 1.5 seconds. A 100% increase in one rate cuts this total by 25%.

**Your first lab.** Use the table below. These are hypothetical requests using rounded rates. Assume sequential phases, no prompt reuse, and no other overhead.

| Request | Input tokens | Output tokens | Prefill tokens/s | Decode tokens/s |
|---|---:|---:|---:|---:|
| A · Source review | 6,000 | 120 | 1,500 | 80 |
| B · Write a tutorial | 600 | 1,200 | 1,500 | 80 |

1. Predict which request benefits more from faster prefill. Explain why before calculating.
2. Compute each phase and total using seconds = tokens ÷ tokens per second.
3. Raise prefill to 2,000 tokens/s. Compute seconds saved and percentage reduction in total time for each request.
4. Return to the original rates. Instead raise decode to 100 tokens/s. Which improvement would you choose for each request?
5. Draw four known prompt positions and two generated positions. Label one computation that can be shared or batched and one dependency that remains.

**Checkpoint.** Explain the difference between a faster phase and a faster request. For the real inventory workload, estimate how many milliseconds the 2,000 target would save over Gold II. Explain why this estimate excludes file search, queueing and network time. The first generated token can come from the final prompt evaluation, so this simplified sum is a planning estimate.

## 02 · Count bytes before timing anything

**Objective.** Distinguish the size of a representation from the amount of data moved.

A bit can hold two states. Eight bits form a byte on Chimera. A 32-bit float occupies four bytes there. A KiB is 1,024 bytes, and a MiB is 1,024 KiB. A decimal GB is 1,000,000,000 bytes. State units every time you divide by elapsed time.

**Lab.** Write a small C++20 program using the standard library. Create two input arrays and a separate output array with std::vector<float>. A vector owns contiguous elements. Its size counts elements, while sizeof(float) gives bytes per element. Index i refers to the element at offset i, starting at zero. Use distinct arrays for this first experiment.

- Produce the elementwise sum for equal lengths. Choose and document behavior for unequal lengths.
- Check empty inputs, a single element, negative numbers and a length of 17. Use exactly representable small integers for the first checks.
- For one million elements, predict the bytes occupied by one array, all three, and the useful bytes read and written in one pass. Ignore allocation overhead. Explain what caches and stores could change about physical traffic.

**Checkpoint.** Show how your code verifies every output element and how you derived the byte count. Explain why sizeof applied to the vector object measures something different.

## 03 · Build a trustworthy timer

**Objective.** Make your measurements survive a change of compiler settings.

A steady clock measures elapsed intervals without following wall-clock corrections. A single tiny operation can take less time than clock overhead. Optimizers can also remove work whose result is never observed.

**Lab.** Move allocation, initialization, verification and printing outside the timed section. Use std::chrono::steady_clock and convert elapsed durations to seconds. Warm up, collect at least nine samples, and report median and range. Consume each result after timing and inspect optimized code for the loop. If you repeat work inside a sample, ensure the compiler cannot collapse identical passes. Compare an unoptimized build and an optimized build with identical inputs.

Suggested commands from a directory containing your own arrays.cpp, with a C++ compiler installed.

```sh
g++ -std=c++20 -Wall -Wextra -O0 arrays.cpp -o arrays-debug
g++ -std=c++20 -Wall -Wextra -O3 -march=native arrays.cpp -o arrays-fast
./arrays-debug
./arrays-fast
```

**Checkpoint.** Explain a suspiciously fast result and design a check for it. Label useful bytes divided by seconds as effective bandwidth. Keep units consistent.

## 04 · Locate the memory hierarchy

**Objective.** Relate changing working-set size to measured throughput.

Caches retain recently accessed data close to the processor. A sequential traversal can use nearby values fetched together. A larger stride can leave most of that data unused.

**Lab.** Sweep the combined footprint of all three arrays from roughly 12 KiB to 192 MiB by doubling element counts. Keep enough repetitions for measurable intervals and the same access pattern. Plot effective GB/s against footprint. Repeat the sweep in reverse. Then try a larger stride at two sizes, adjusting useful bytes for the elements actually visited.

**Checkpoint.** Identify one change in the curve, give two plausible explanations, and propose a test that distinguishes them. A timing bend alone cannot identify a cache level.

## 05 · See what the compiler did

**Objective.** Connect C++ loops with scalar and vector instructions.

SIMD instructions apply an operation across several lanes. For example, a 128-bit register holds four 32-bit values. The compiler may choose different widths or generate extra code to handle leftover elements.

**Lab.** Generate a compiler report and assembly for your own loop.

```sh
g++ -std=c++20 -O3 -march=native -fopt-info-vec-all=vector.txt -S -masm=intel arrays.cpp -o arrays.s
```

Match a report entry to the source loop. Find a load, arithmetic operation and store. Compare a multiple of the observed lane count with one extra element. Repeat with vectorization disabled using GCC's -fno-tree-vectorize and otherwise identical flags.

**Checkpoint.** Predict where wider instructions help least using your Lesson 4 plot. Test that prediction. Record compiler version and actual instructions before attributing changes to Zen 5.

## 06 · Reuse a matrix across tokens

**Objective.** Explain why batching can change throughput even when the mathematical result is the same.

A dot product multiplies corresponding elements and sums them. A matrix product builds each output from one row and one column. For X shaped B × K and W shaped K × N, the result has shape B × N. Think of B as known token positions and W as a shared set of weights. A conventional estimate counts about 2BKN floating-point operations.

**Lab.** Multiply a tiny rectangular example by hand. Implement a straightforward CPU reference. Compare B separate row products against one batched product with an intentionally chosen loop order that reuses weights. Try B = 1, 8, 32 and 128 with K = N = 512. Begin with small integers, then use fractional data and a higher-precision reference. Report time per row, total time and maximum error.

**Checkpoint.** Calculate operations divided by minimum useful bytes if each input is read once and the result written once. This idealized arithmetic intensity is a model. Explain what could force repeated reads. Relate your measurements to prefill and decode without claiming this tiny dense product reproduces a mixture-of-experts model.

## 07 · Move the array lab to HIP

**Objective.** Separate GPU execution time from transfer and launch overhead.

A GPU kernel runs many instances of a function. A grid contains blocks, and each block has threads. A final partial block needs bounds checks. Kernel launches can return before the GPU finishes.

**Lab.** In a separate ROCm development environment, port Lesson 2 to HIP. Begin with one output per thread. Verify return codes, allocation and copy sizes, launches and completion. Compare against your CPU reference for 1, 255, 256, 257 and one million elements. Handle empty input without launching a zero-sized grid.

Measure device work with HIP events on the same stream, waiting for the end event. Also measure wall time across the full operation including transfers. Keep Millet idle during dedicated GPU measurements and preserve its working image.

**Checkpoint.** Explain a case where the GPU wins on kernel time but loses end to end. Draw the data path and mark every host wait.

## 08 · Find the bottleneck

**Objective.** Use a simple roofline estimate to decide what to optimize.

A rough upper bound on operations per second is the smaller of compute capacity and bandwidth times arithmetic intensity. Use the same precision and memory level throughout. A measured bandwidth from an unrelated device is a poor input.

**Lab.** Port a small matrix product to HIP and validate it against Lesson 6. Compare a simple version with one that reuses a tile of data within a block. Use a size that leaves a partial tile. Ensure every thread that must reach a block barrier does so, and guard out-of-range loads. Record elapsed time, operations/s and error. Keep host copies separate.

**Checkpoint.** Identify which bound you expected to dominate, what you observed, and one profiler measurement that would challenge your explanation. Treat theoretical ceilings as bounds, never promised throughput.

## 09 · Connect the lab to a transformer

**Objective.** Explain why model size alone cannot predict latency.

Tokens become vectors. A model transforms those vectors through many layers. Attention combines information from permitted positions. A KV cache retains keys and values for later use. A router in a mixture-of-experts layer selects expert computations for each token. Different input batches can involve different sets of experts. Quantized weights also require representation-specific work.

**Lab.** On paper, route six tokens to four experts with two distinct choices per token. Create one schedule with concentrated choices and another with evenly distributed choices. Put two experts on each of two hypothetical devices. Count assignments, distinct experts, and tokens that touch both devices. This toy placement differs from Spitfire's layer-based setting.

**Checkpoint.** Explain why an identical assignment count can produce different memory traffic. Identify one simplification that breaks when moving from this exercise to the actual model.

## 10 · Read the scheduler

**Objective.** Separate a measured setting change from a proven explanation.

Use the patched source tree from the r527 port. In ggml/src/ggml-backend.cpp locate sched_pipe_on, GGML_SCHED_PIPELINE and ggml_backend_sched_compute_splits. The local helper caches the setting. Use separate server processes when comparing settings.

**Lab.** Trace the default and disabled paths. Record where the setting is consulted, buffers are acquired or released, host weights move, and execution waits. Draw both paths. Attach a file, function and revision to each claim. The earlier logs reported 36 host-weight splits and one 176 MiB staging buffer in a pipeline-enabled run. Find out whether that record describes allocation, transfer volume or elapsed time.

**Checkpoint.** Propose two competing explanations for the prefill regression. For each, name a measurable prediction and an observation that would disprove it. Give Athena one bounded source question and independently verify the returned evidence if a researcher is available.

## 11 · Reconstruct the experiment

**Objective.** Audit an existing performance claim from raw data before running another test.

These are prompt rates from the original inventory experiment, rounded to two decimals. Gold used the default staging path. Gold II disabled it. Both disabled experimental MoE host offload. The full order was Gold, Gold II, dense, dense, Gold II, Gold. The dense alternative is omitted from this two-configuration exercise.

| Pass | Setting | Revision 0 | Revision 1 | Revision 2 |
|---|---|---:|---:|---:|
| 1 | Gold | 1161.45 | 1316.93 | 1314.21 |
| 2 | Gold II | 1611.91 | 1704.07 | 1707.92 |
| 5 | Gold II | 1607.45 | 1699.22 | 1700.44 |
| 6 | Gold | 1218.05 | 1312.95 | 1312.43 |

**Lab.** Calculate pooled medians, relative change and time saved for 5,829 tokens. Compare the first inventory request with later requests. Identify what is confounded by always sending revision 0 first. Design a rotation that separates prompt content from request position. Treat repeated requests within one server launch as related observations.

**Checkpoint.** Explain why a roughly 29.49% rate gain does not save 29.49% of prompt time. Suggest a fresh run that could distinguish warm-up effects from workload effects. Preserve all samples, including slow ones.

## 12 · Defend an original optimization

**Objective.** Make one change whose effect you can explain, measure and reverse.

1. Keep the known-good image and the 12-layer configuration. Reproduce a baseline on Chimera and record image ID, source revision, flags, model, device state, prompt lengths and memory headroom.
2. Collect a timeline for one prefill. Identify time spent on work, transfers and waits. Use a separate unprofiled run for final throughput.
3. Select one change from your evidence. Write a hypothesis, expected direction, failure condition and rollback plan before editing. Choose acceptable decode and memory tradeoffs before seeing results.
4. Compare original and candidate in forward and reverse order. Rotate prompts across restarts. Repeat across independent sessions. Verify actual prompt counts and cache reuse. Track first-token latency, prefill, generation, peak sampled memory and failures.
5. Compare outputs and a reference computation. Check finite values, shape, error tolerances and representative prompts. Use retrieval as a smoke test. Matching hashes alone cannot establish general numerical correctness.
6. Present a one-page decision to keep, revise or reject the change. Include raw observations, scatter, limits, costs, and the smallest follow-up experiment. A faster result with an unexplained correctness failure stays experimental.

**Final review.** Can another developer reproduce your baseline? Can you explain the relevant code path without notes? What evidence would make you reverse your conclusion? How much time does the change save on a real source-review request?

## Research journal

Copy this page for each experiment. Keep the data beside the code that generated it.

- Date, lesson and question
- Machine, revision, build flags and workload
- Prediction and what would disprove it
- One variable changed and controls held fixed
- Raw measurements, units and correctness checks
- Interpretation, competing explanation and uncertainty
- What I can now explain independently
- Hints or assistance I used
- Next bounded experiment

**Resume with a mentor.** Share your most recent entry and ask for a review of the first unsupported assumption. Keep ownership of your implementation. If you need a refresher, ask for a small example on a different input.
