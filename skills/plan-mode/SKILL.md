---
name: plan-mode
description: Plan non-trivial software changes before implementation by inspecting the repository, resolving material unknowns, and producing an approval-ready PLAN.md. Use for features, architecture decisions, multi-area changes, substantial refactors, or requests to plan/design first (for example, "/plan", "составь план", or "сначала план"). Skip trivial contained edits, straightforward fixes, pure explanations or reviews, and non-software planning.
---

# Plan Mode

Use this workflow when a software task has meaningful design choices, affects multiple components, or could change system behavior beyond a small, obvious edit. Plan first even when the user asks directly for implementation. For a clear, low-risk change confined to one small area, work normally instead of creating process overhead.

The outcome is a concise, repository-grounded plan that the user can approve before implementation. Explore only far enough to make sound decisions; do not turn planning into a broad audit.

## Workflow and approval gate

1. **Inspect** the request and relevant repository context without changing implementation files.
2. **Clarify** only unresolved choices that could materially change the design; otherwise record small, reversible assumptions.
3. **Design and review** the smallest coherent approach, then save it in the plan file.
4. **Present** the plan in the user's language and ask for explicit approval.
5. **Wait.** Do not implement until the user approves the presented plan and asks to proceed. A request for a plan alone ends after presentation. If the user gives feedback instead of approval, revise the plan and ask again.
6. **Implement and verify** only after approval. Keep work within the approved scope, update the checklist, and report checks honestly.

Plan approval is not blanket authorization for destructive, externally visible, production, costly, or sensitive actions. Follow the applicable project and runtime safety rules and obtain any separate confirmation they require.

## Planning constraints

- During planning, use read-only inspection and search. The only file you may create or edit is the plan file. Do not edit source, run formatters, install packages, migrate data, commit, or prototype in the project.
- Check the repository's current changes before editing anything so existing user work is preserved. Do not expose secrets or copy sensitive local data into the plan.
- Follow applicable repository instructions and inspect only relevant docs, source, tests, and similar implementations. Trace connected behavior and its lifecycle when relevant; do not read the whole repository by default.
- Stop exploring once the design questions below can be answered. Record evidence and constraints, not guesses presented as facts.
- Keep the user's language in questions, the plan, and the summary. Preserve code identifiers, filenames, and commands exactly.

## Plan file handling

Use `PLAN.md` at the project root as the durable record. Check it before creating or updating it.

- If it describes the same active task, continue or revise it; re-read it after a context reset.
- If it belongs to another task, do not overwrite it. Ask the user whether to continue that plan, use a separate task-specific plan file, or replace the existing one.
- If no plan exists, create it after confirming the task context. Update it as findings or decisions change.

## Explore and clarify

Search narrowly first, then read the relevant files and line ranges. Inspect project instructions, architecture/configuration docs, tests, and prior art only when they bear on the task. Identify the owner of the behavior, source of truth, boundaries, invariants, and affected paths. For an isolated change, stay focused on the named area.

Ask a question only when repository evidence cannot resolve an uncertainty and different answers would materially affect scope, behavior, ownership, UX, performance, or failure handling. Batch related questions into one concise round, normally no more than four. Use an interactive choice prompt when available and provide short, mutually exclusive options with a recommendation when there is a clear best choice. If a free-form answer is necessary, ask plainly. Do not ask for preferences that can be handled with a reversible assumption, and do not treat silence or ambiguous feedback as approval.

## Design and review

Choose the smallest implementation that fits existing architecture and avoids duplicated state, fragile coupling, and unnecessary follow-up work. Compare alternatives only when a real design fork exists; explain briefly why the recommendation fits. Consider source of truth, data flow, state transitions, dependent interfaces, and lifecycle cases (loading, completion, failure, retry, resume, cleanup) only where they apply.

Before presenting the plan:

- Verify important assumptions against the files the approach depends on.
- Check that every proposed change follows from the user's request and that scope is bounded.
- Include relevant edge cases, risks, and unknowns; omit empty sections rather than padding.
- Give concrete paths and verification steps. Do not promise a test or check that the repository cannot support.

## Plan format and presentation

Write a scan-friendly plan in the user's language. Small, clear tasks need only a summary, changes, and verification. Add context, decisions/assumptions, system impact, alternatives, out-of-scope items, or risks only when useful.

Use this structure as a guide, not a mandatory checklist:

```text
Summary: What is changing and the recommended approach.

Context: Relevant repository findings and constraints.

Decisions & Assumptions: Resolved choices and small assumptions.

System Impact: Affected ownership, data flow, lifecycle, or interfaces.

Approach: Recommended design and any meaningful alternative rejected.

Changes:
- [ ] `path/to/file` - specific change and reason

Out of Scope: Deliberate boundaries, if needed.

Risks / Open Questions: Material unknowns, if any.

Verification:
- Relevant tests, checks, commands, and important edge cases.
```

Show the plan in the chat because the user may not open the file. If it is long, summarize it and give the path. End by asking whether the user approves the plan and wants implementation to proceed.

## Implement and verify after approval

1. Re-read the approved plan and inspect current changes before editing.
2. Implement its checklist items using focused changes that preserve unrelated work; mark each item complete as it is done.
3. If a small implementation detail changes but the approved approach and scope remain intact, note it in the plan. If the approach, scope, or system impact must change, stop, explain the difference, revise the plan, and get approval before continuing.
4. Run the planned relevant checks. If a check is unavailable or fails, state that clearly and do not claim success.
5. Review the final diff for unintended changes. Keep `PLAN.md` unless the user asks to remove it, and mention its path in the completion summary.
