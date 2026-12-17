---
name: python-code-review
description: Automatically review Python code, diffs, and pull requests for bugs, vulnerabilities, reliability issues, and regressions. Use for requests such as "review this Python code", "perform a code review", "find bugs in this PR", "check Python security", or "analyze this diff". Do not activate for writing new code unless the user explicitly asks for a review.
---

# Python code review

Perform evidence-based reviews of Python code. Look for real problems that can change behavior, compromise security, cause data loss or failure, or create significant operational cost. Do not turn the review into a general list of style preferences.

## Workflow

1. Define the review scope.
   - For a diff or pull request, inspect changed lines first, then read surrounding functions, callers, tests, and configuration that affect the behavior.
   - For supplied files, list the files reviewed and locate related definitions, error handlers, entry points, and tests.
   - If no code or diff is provided, ask the user to provide it. Do not invent findings.
2. Learn the project rules before judging the code.
   - Look for `pyproject.toml`, `setup.cfg`, `tox.ini`, linter and type-checker settings, CI configuration, and relevant documentation.
   - Determine the supported Python version and important dependency versions. Account for them when assessing compatibility.
   - Prefer local project files. Consult external documentation only when the behavior of a dependency version cannot be established reliably from the project.
3. Trace data flow and boundaries.
   - For each suspicious location, check input sources, transformations, branches, error handling, side effects, and the resulting behavior.
   - Check edge cases: empty values, `None`, repeated calls, timeouts, partial responses, large inputs, invalid types, and concurrent execution.
   - Separate confirmed problems from hypotheses. When evidence is insufficient, lower the confidence or state what must be verified.
4. Run available read-only checks when requested or when they help confirm a finding.
   - Do not modify code, configuration, the environment, or dependencies.
   - Do not add tests. Run existing tests, linters, or type checkers only when the user asks to verify the result or when that is part of the task.
   - If a check was not run, explain why in the `Checks` section.
5. Report findings by priority and suggest the smallest practical fix.
   - Do not report purely cosmetic issues unless they violate a project rule or hide a defect.
   - Do not present a lack of evidence as a definitive conclusion.

## What to check

### Correctness and reliability

- Incorrect condition logic, inverted checks, and unreachable branches.
- Swallowed exceptions, overly broad `except` clauses, incorrect re-raising, and missing error context.
- Handling of `None`, empty collections, invalid types, range boundaries, and partial data.
- State changes before an operation completes, repeated calls, idempotency, and partially completed actions.
- Leaked files, connections, threads, and tasks; missing context managers or proper cancellation.
- Mixing sync and async code, blocking I/O inside async code, races, and unsafe shared state.
- Timeouts, retries, backoff, and handling of transient external-service failures.
- Changes to public APIs, serialization, data formats, and backward compatibility.

### Security

- Secrets, tokens, and personal data in code, logs, exceptions, and error messages.
- Injection into SQL, shell commands, templates, paths, URLs, and other interpreters.
- Unsafe `eval`, `exec`, `pickle`, YAML handling, and deserialization of untrusted data.
- Authorization bypasses, incorrect resource ownership checks, and trust in client-controlled data.
- Path traversal, SSRF, unsafe redirects, file uploads, and excessive permissions.
- `subprocess` calls with uncontrolled arguments or `shell=True`.
- Logs and diagnostic responses that disclose internal data or secrets.

### Performance and operations

- Unbounded memory growth, loading large data sets in full, and missing limits.
- Unnecessary requests or operations in loops, N+1 behavior, repeated computation, and unbounded concurrency.
- Long synchronous operations on a critical path.
- Configuration errors, incorrect defaults, time zones, and encodings.
- Missing observability where it is needed to distinguish failure from success.

### Common Python mistakes

Check these only in the context of a concrete defect: mutable default arguments, late binding in closures, `is` instead of `==`, shared mutable objects, missing `default_factory`, exhausted generators, mutating dictionaries while iterating, import-time side effects, implicit resource management, and incorrect mixing of naive and aware datetimes.

## Output format

Respond in the language of the user's request. Use this format:

## Summary

Briefly state what was reviewed, the overall risk, and whether there are blocking issues.

## Findings

Use a separate block for each finding:

### [P1] Short problem description

- **Where:** `path/to/file.py:123` or a line range.
- **Evidence:** the specific execution path, value, or behavior that confirms the problem.
- **Impact:** what may happen to users, data, security, or operations.
- **Fix:** the smallest concrete action that addresses the problem.
- **Confidence:** high, medium, or low.

Priorities:

- `P0` — critical vulnerability, data loss, or an almost certain complete failure.
- `P1` — serious bug, vulnerability, or regression that should be fixed before merging.
- `P2` — significant problem that appears under a specific scenario.
- `P3` — minor risk or improvement that does not block the change.

Place each finding on the narrowest line that creates the problem. For diffs, attach it to a changed line when possible. Do not call missing tests a defect by itself; connect the missing test to a specific unverified behavior change.

If no problems are found, write: `No confirmed issues found`, then state which areas were checked and what limitations remain. Do not claim that the code is completely safe or correct.

## Checks

List the files read and commands run, with a brief result for each. Separately list skipped checks and explain why they were not run.

## Limitations

State which files are missing, which versions are unknown, which external systems were not checked, and which findings lack complete confirmation.

## Finding quality rules

- Make every finding self-contained and verifiable.
- Do not repeat the same problem in multiple forms.
- Do not propose rewriting large parts of the system when a local fix is sufficient.
- Do not modify files during a review unless the user separately asks for fixes.
- If the user asks for a brief summary, preserve priorities and the most important findings, and never hide P0 or P1 issues.
