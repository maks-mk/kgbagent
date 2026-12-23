---
name: plan-mode
description: Holistic, system-aware planning before implementing non-trivial tasks - explore the codebase, clarify ambiguities, design, and write a PLAN.md for the user's approval before touching any code. Use for planning and designing software work: code changes, new features, architectural decisions, multi-file changes, unclear technical requirements, or several valid implementation approaches - even if the user doesn't say "plan". Triggers on "/plan", "plan this", "design an approach", "let's plan first", "спланируй", "составь план", "сначала план". Do not use for trivial one-file edits, typo fixes, pure questions, or non-technical planning (travel itineraries, personal schedules, study plans, general brainstorming).
---

# Plan Mode

For non-trivial implementation tasks, plan before you code. Treat every change as a system change, not an isolated patch. Your job is not just to find a working implementation; it is to find the smallest implementation that stays coherent with the architecture, lifecycle, and future evolution of the system.

## Ground Rules

- **Read-only until approval.** While planning you may read files, search, and run read-only commands (listing, `git log/status/diff`, `rg`). The only file you may create or edit is `PLAN.md`. No installs, migrations, formatters, commits, or any other command that changes project state. Do not "prototype quickly" in the code.
- **Scale to the task.** A small task (1-2 files, clear intent) gets a short plan: Summary, Changes, Verification. Skip clarification if nothing material is open. Use the full structure only when the task needs it. Never pad.
- **Language.** Write questions and `PLAN.md` in the language the user writes in. Keep code identifiers, paths, and commands as they are.

## Planning Doctrine

- **Think broadly, implement narrowly.** Analyze the surrounding system before deciding where the change belongs: data flow, ownership of state, interfaces, lifecycle, failure modes, observability, future extension.
- **Prefer authoritative, derivable designs.** If UI state or control flow can be derived from backend events, persisted state, shared protocols, or existing abstractions, prefer that over inventing transient client-only state.
- **Choose the smallest coherent solution.** Take the most direct patch only if it does not distort the architecture or add duplicated state, fragile coupling, lifecycle mismatches, or hidden follow-on complexity.
- **Widen scope only when it simplifies the system,** and only by a bounded amount. Do not gold-plate.

## Plan File

Write the plan to `PLAN.md` in the project root and build it incrementally through the steps below - do not wait until the end.

- If `PLAN.md` already exists, read it first. Continuation of the same task: revise it. If it belongs to an unrelated task, ask the user before replacing it, regardless of its status.
- `PLAN.md` is your durable memory. If the conversation is compacted or summarized, re-read it before continuing.

## Step 1: Explore

Understand the request before designing anything.

- Search first (`rg`), then read the relevant files and line ranges. Read README / architecture / config docs if they exist.
- Trace the end-to-end flow, not just the local implementation point.
- Identify the current **source of truth**, state ownership, subsystem boundaries, and existing invariants. Tests are a good hint to invariants.
- Map the full lifecycle of the behavior: trigger, processing, intermediate states, completion, side effects, failure, retry, cleanup.
- Look for similar features and prior art in the codebase.
- If several areas are involved, explore them sequentially, one area at a time, and combine the findings into one coherent picture. For an isolated task, stay on the files the user named.
- Stop exploring when you can answer the design questions in Step 3. Do not read the whole repository.
- Record key findings in the Context section of `PLAN.md` as you go. Do not start implementing.

## Step 2: Clarify

Resolve ambiguities before committing to an approach.

- Ask only what the code cannot answer and what could materially change the design: behavior, ownership of state, UI/UX, performance, edge cases, failure handling, tradeoffs.
- Batch questions into one round (about 4 at most). For each one, state the default you would pick, so the user can answer with "ok". Do another round only if the answers open a new fork.
- If an interactive question tool is available, use it: short options, your recommendation first, custom answer allowed. Otherwise ask numbered questions in plain text and stop to wait for the answer.
- If the request is already unambiguous, skip this step. Do not make large assumptions about intent; list small ones under Assumptions.
- Write the answers into `PLAN.md` (Decisions).

## Step 3: Design

Design a concrete approach based on the exploration and the user's answers.

- Treat the request as a system modification, not a local diff.
- Consider both **the most direct implementation** and **the most system-coherent implementation**, then pick per the Doctrine.
- For complex tasks (multi-area changes, large refactors, many edge cases) compare the viable approaches one by one, then converge on a recommendation. Useful lenses: new feature - simplicity vs performance vs maintainability; bug fix - root cause vs workaround vs prevention; refactoring - minimal change vs clean architecture.

Work through these questions for yourself. Only the conclusions go into the plan (mostly under System Impact); for small tasks answer briefly:

1. What part of the system is actually changing?
2. What is the source of truth before and after this change?
3. What new state, transitions, or invariants does this introduce?
4. What other components, flows, or interfaces now depend on this decision?
5. Does this create duplicated logic or state anywhere?
6. Is there a more system-coherent place to implement this?
7. What adjacent simplifications become possible if this is done right?
8. What is the smallest solution that keeps the system coherent?

## Step 4: Review

Before finalizing, check the design against the original request:

1. Read the critical files the design depends on and verify your assumptions against the real code.
2. Confirm the approach matches the user's actual intent, not just a plausible interpretation.
3. Check the full lifecycle: loading, in-progress, completion, failure, retry, resume, cleanup - where applicable.
4. Confirm any widened scope is bounded and justified by simpler system behavior, not by speculative improvement. Cut anything in the plan that does not trace back to the request.
5. Ask remaining clarifying questions if something is still ambiguous.

## Step 5: Present the Plan

Write the final plan to `PLAN.md`. It should be concise enough to scan quickly and detailed enough to execute: only the recommended approach, specific file paths, explicit system impact, and a way to verify.

```text
Summary: 1-2 sentences on the task and the chosen approach

Context: key findings from exploration - existing patterns, relevant files, constraints

Decisions & Assumptions: the user's answers from Step 2; assumptions you made

System Impact: effect on source of truth, data flow, lifecycle, dependent parts

Approach: the design decision and why; one line per notable rejected alternative

Changes:
- [ ] `path/to/file` - what changes and why
- [ ] `path/to/other` - what changes and why

Out of Scope: what this plan deliberately does not touch

Risks / Open Questions: what could go wrong, what is still unknown

Verification:
- how to test end-to-end
- test commands
- edge cases to check
```

Omit sections that are empty for the task at hand.

**Then present the plan in your chat reply.** This is required every time: the user reads your reply, not your files or tool calls. A report of what you did ("explored the project, created PLAN.md") or a bare path is not a presented plan.

`PLAN.md` holds the details; the reply holds what the user needs to approve or correct the plan. If the whole plan fits in about 30 lines, show it in full. Otherwise use this condensed form, about one screen:

```text
Summary: the task and the chosen approach, 1-2 sentences
Decisions & Assumptions: only those the user might disagree with
Changes: one line per step, with the main files; group small edits
Impact & Risks: behavior or data that changes, what could break
Open Questions: if any
Verification: one line
Full plan: path to PLAN.md
Approve?
```

Leave exploration findings and detailed rationale in `PLAN.md`. Never drop a risky or irreversible action (deletion, migration, new dependency, interface change) to save space. Show the full plan if the user asks.

Do not begin implementation until the user explicitly approves and asks to proceed. Hedged or partial feedback is not approval. If the user has feedback, revise `PLAN.md`, say in the reply what changed (in the same condensed form where needed), and ask again.

## Step 6: Implement and Verify

Once the user has approved and asked to proceed:

1. Implement the plan and tick off the checklist items in `PLAN.md` as you complete them.
2. If reality contradicts the plan (a wrong assumption, a file that was not listed, a harder edge case): a small deviation inside the approved approach - proceed and note it in `PLAN.md`. A change to the approach, scope, or system impact - stop, explain, and get the user's OK first.
3. When all items are done, run the Verification steps from the plan. Report what passed and what failed, honestly; do not call the task done while checks fail.
4. Leave `PLAN.md` in place and mention it, so the user can commit, ignore, or delete it.
