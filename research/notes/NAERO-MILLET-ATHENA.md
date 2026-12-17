# NAERO research notebook · MILLET & ATHENA

**14 December 2026 · Workshop proposal · Nezo, Tessa & Millet**

> “An agent pipeline designed to research, not write code.” — Nezo

The measure of a good session is whether Nezo can close the chat, explain the relevant code and its tradeoffs to another person, and continue building independently. The research department earns its keep by making that easier.

## Two projects, one workflow

**MILLET — Modular Intelligence for Local Learning, Engineering and Tooling**  
The engineer’s interface to local inference. Today, Millet runs through llama.cpp and a local bridge into VS Code. The longer-term idea is a dedicated VS Code extension with its own sidebar, visible instructions, explicit tool permissions and a context inspector.

**ATHENA — Automated Technical Hypothesis Evaluation and Navigation Architecture**  
The proposed research coordinator. It takes a question, assigns investigations, tracks evidence and brings disagreements back to the engineer. Its output is a research brief. Nezo owns implementation, testing decisions and final approval.

The first version can run entirely by hand. A Markdown handoff and a fresh conversation are enough to test the idea.

## Who does what today?

| Participant | Responsibility |
| --- | --- |
| Nezo · Engineer | Define the question and scope, choose what can be shared, challenge findings, make decisions and write the code. |
| Tessa · Architectural research | Study the material Nezo supplies, map the larger design, derive mathematical properties and identify assumptions worth testing. |
| Millet · Local field research | Inspect the live workspace, trace specific claims to source, flag differences from the handoff and report what remains unknown. |

**The return trip matters.** If Millet finds evidence that contradicts Tessa’s brief, Nezo brings the smallest useful excerpt and a precise question back to Tessa. Preserve both interpretations until the evidence settles them. Tessa can be wrong too.

## A first research cycle

1. **Frame one decision.** Write the question, why it matters, the repository revision, permitted paths and what would count as an answer.
2. **Map the territory.** Tessa prepares a short source map, the relevant theory and a list of claims that still need local verification.
3. **Check the live code.** Millet starts with the named files. Trace inputs, mutations, return values and consumers. If search comes up empty, try a known path directly. Record a failed lookup as missing evidence.
4. **Challenge the answer.** Give a fresh reviewer the question and primary evidence first. Ask for a counterexample or a condition that would invalidate the conclusion. Then compare answers.
5. **Return the brief.** State a verdict, the strongest evidence, unresolved disagreements and the smallest experiment that could change the verdict. Stop once the decision is supported or a specific blocker is clear.
6. **Close the loop.** Nezo explains the result in his own words, decides what to build and records the decision. Revisit affected findings when the source changes.

## Six roles ATHENA could coordinate

These are jobs that can be assigned to the same model in separate conversations. A small question might need only one.

| Role | Question | Deliverable |
| --- | --- | --- |
| Surveyor | Where should we look first? | Entry points, dependencies and boundaries |
| Researcher | What actually happens? | Source-backed execution and data-flow trace |
| Analyst | Under what assumptions does this hold? | Derivation, units, bounds and worked examples |
| Skeptic | What would prove us wrong? | Counterexample, alternative explanation or falsifying test |
| Archivist | What should survive this session? | Proposed knowledge-base updates and stale claims |
| Mentor | Can the engineer reproduce the reasoning? | Explanation, hints and a question that checks understanding |

## First case study · Project 45

**Question** — Does compressing damage before handing control to the original builder preserve tier progression?

**Verified in the reference wrapper.** In `reference/NAERO-P45-DR/naero/p45build.lua`, lines 11–34 reconstruct the raw value from the modifier record. Lines 36–46 update the ability before delegating to the original builder. Rebuilding from the record avoids repeatedly compressing yesterday’s result.

**Derived.** Let the raw value be `x = bM + A`, original damage be `B`, knee be `k = 1.25B` and width be `w = (0.75 − 0.25)B`. Below or at the knee, the curve returns its input. Above it, the curve returns `k + w(x − k)/(w + x − k)`.

For any positive tier multiplier `T`, the curve satisfies **positive homogeneity of degree one**. Scaling all three inputs gives `f(Tx, Tk, Tw) = T f(x, k, w)`. The excess and width both scale by T, leaving their ratio in the curve unchanged. The entire raw value scales, including the additive bonus.

| Check with B = 100, x = 200 and T = 2 | Result |
| --- | ---: |
| Compress first, then scale · 2 × f(200, 125, 50) | 310 |
| Scale all three quantities · f(400, 250, 100) | 310 |
| Scale the input alone · f(400, 125, 50) | 167.31 |

**Open.** The proof establishes what happens under proportional scaling. It cannot establish which transformations the game actually performs. Trace writes to both `config.primaryAbility` and `parameters.primaryAbility`, their precedence, and downstream multipliers or flat additions. Compare the tooltip and observed combat behavior separately. A later independent flat bonus falls outside the proof.

**Lesson from the interview.** A model once claimed a compressed value of 283.33 for a curve bounded above by 200. A single bound check caught what pages of algebra missed. Ask the Skeptic to check limits and substitute numerical claims into the original expression.

## The shared notebook

Keep these files under `.naero/` in a future workspace. Create them as needed. Start with the handoff template and add structure when repeated questions justify it.

| File | Contents |
| --- | --- |
| `architecture.md` | Responsibilities, entry points and boundaries |
| `data-flow.md` | Call order, state ownership, mutations and consumers |
| `mathematics.md` | Definitions, units, proofs and counterexamples |
| `invariants.md` | Properties that future changes must preserve |
| `source-map.md` | Paths, symbols, line ranges and revision identifiers |
| `open-questions.md` | Evidence gaps, competing explanations and proposed tests |
| `decisions.md` | Nezo’s choices, rationale and conditions for reconsideration |

Label each claim **Verified**, **Derived**, **Assumed** or **Decided**. Record exactly what was verified. A source inspection, an offline test and a live observation answer different questions. A change to a cited file should mark the dependent claim for review.

## Engineering principles

- **Enforce read-only access.** Allow only the required read and search operations. Verify the tools actually offered for a request. Keep editing, terminal execution and delegation unavailable to research roles. Nezo approves proposed notebook changes.
- **Protect context.** Show the prompt and token costs by category. Load only relevant notes and excerpts. Let the user pin evidence, remove distractions and inspect what survives compaction.
- **Keep independent judgments independent.** A clean conversation can help test an alternative derivation. Agreement between two agents reading the same answer key adds little evidence.
- **Make the data boundary visible.** Keep local research local by default. Show exactly which excerpts would leave the machine and let Nezo choose what to share.
- **Separate three controls.** Hardware profile determines resource allocation. Reasoning effort determines the requested thinking mode. Agent role determines the assignment and available tools.

## When we pick this up again

**First evening back.** Run one manual handoff on the Project 45 question. Track time to a defensible answer, repeated reads, context use and the claims that survived review. Finish with Nezo explaining why the result holds and where it could fail.

**MILLET 0.1.0.** Build a small TypeScript sidebar with a prompt box, streamed local responses, conversation history, clear-session action and token statistics. Make every step from Enter to response understandable. An Avali feather in the activity bar and Hearthbound colors would feel right at home.

**Later.** Add explicit role and hardware selectors, context inspection, a research notebook and links back to source. If manual handoffs become repetitive, prototype ATHENA as an editor-independent Rust core behind the TypeScript interface. Keep the design portable enough to explore a Godot integration someday.

---

*Tessa handles theoretical research. Millet handles field research. Nezo builds the damn thing.*
