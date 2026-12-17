# Raphael and Ciel

**Design note for the NAERO Integrated Research Environment (IRE)**

The engineer decides when to learn a technique and when to delegate it. Either way, the next session should be able to reconstruct the work from evidence.

| Responsibility | Raphael | Ciel |
|---|---|---|
| Primary goal | Help the engineer reach and defend a solution | Deliver a verified solution with a path to understanding it |
| Research | Trace subsystems, gather evidence, prepare a project outline | Establish scope, constraints, dependencies and risks |
| When the engineer gets stuck | Challenge one assumption, offer a hint, then narrow the problem | Resolve the blocker within scope and document the choice |
| Implementation | Leave the solution to the engineer unless explicitly requested | Implement the agreed change and validate it |
| Handoff | Sources, counterexamples, open questions and a next experiment | Change summary, evidence, test results, trade-offs, rollback and study excerpts |

## One question, two workflows

A Starbound weapon receives a tier multiplier after a damage curve. Can the multiplier move before the curve?

**Raphael** traces where the builder reads damage and where the wrapper derives the knee and width. It asks Nezo to try a value that stays above the knee in both orders. That example challenges the idea that a difference requires crossing the knee. Nezo writes the proof and chooses the implementation.

**Ciel** traces the same paths, implements the agreed behavior and adds boundary tests. It leaves a short derivation showing why scaling the value, knee and width together preserves the result. It separately identifies which quantities the builder actually scales. A mathematical identity alone cannot establish what the code does.

## Knowledge continuity

A handoff should let a second engineer reproduce a result or challenge it. Record the following with each investigation.

1. The goal, acceptance criteria, working revision and scope of permission.
2. Evidence inspected, including paths, lines or commit IDs, and any missing evidence.
3. What changed, which alternatives were rejected and why.
4. Checks run, inputs, observed outcomes, failures and checks still outstanding.
5. Recovery steps, open questions and a short study exercise for later.

For an urgent dependency fix, Ciel could prepare a minimal patch and regression test. In a later Raphael session, the engineer could reconstruct the original failure using the saved fixture, then explain why the fix works. A class transition preserves the evidence. It grants no additional access to credentials, deployment or destructive operations.

## Implementation status

The [Raphael Research extension](../integrations/raphael/README.md) supplies a read-only workspace interface to Millet. The [host controller](../releases/Z5R1/README.md) manages local inference modes. Ciel, automatic class transitions, cross-agent handoff and a distributed Magallan node remain design proposals. This archive contains no command to activate them.
