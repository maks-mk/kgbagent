---
name: skill-creator
description: Create, improve, test and package Agent Skills (SKILL.md folders). Use when the user wants to make a new skill, turn a finished workflow into a skill, edit or fix an existing skill, check that a skill works, compare versions, tune when it triggers, or pack it into a ZIP. Also for requests in Russian such as "создай скилл", "сделай из этого скилл", "улучши скилл", "проверь скилл".
license: Apache-2.0, see LICENSE.txt and NOTICE.md
compatibility: Works with file read and write. Scripts need Python 3.10+ (standard library only) and a way to run commands; without them follow the manual checklist.
---

# Skill Creator

Build skills that another agent can follow without your context, and check that they actually help.

## Loop

1. Capture intent
2. Research
3. Write the skill
4. Validate
5. Test in clean chats
6. Improve, then repeat 4 to 6
7. Tune the description (optional)
8. Package

Start at whatever step the user is on. If they say testing is not needed, skip steps 5 to 7.

`<creator>` below is the folder that holds this file. Use `python` on Windows and `python3` where that is the command.

## 1. Capture intent

Take answers from the conversation first: steps already performed, tools used, corrections the user made, input and output formats. Ask only for what is still missing:

- What should the skill let the agent do?
- Which user requests should activate it, and which similar ones should not?
- What does a good result look like?

For an existing skill: keep its name and folder, copy the whole folder to a workspace as a snapshot before editing, and never drop files you did not mean to remove.

## 2. Research

Read the project files, docs and examples the skill depends on. Search the web if you have that tool; otherwise ask the user for sources. Do not put unverified commands or API details into a skill.

## 3. Write

Read `references/writing.md` before writing or restructuring a skill.

Write every skill in English. Use English for the frontmatter, `SKILL.md`, references, examples, evals, and other supporting files so skills remain consistent and reusable across users and agents.

Develop new skills in a working folder **outside** the agent's skills directory, so baseline test runs cannot see them.

## 4. Validate

```
python <creator>/scripts/validate.py <skill-dir>
```

If `read_file` or the skill loader truncates long output, add `--read-limit <chars>` with that limit. Fix all errors and judge each warning.

Without Python check by hand: folder name equals `name`; `name` is lowercase letters, digits and single hyphens, 64 characters at most; `description` is 1 to 1024 characters; every referenced file exists; only one SKILL.md.

## 5. Test

Read `references/testing.md`. There are no subagents to assume: each real test run happens in a **new chat** (or through a command the user configures). Running a test yourself in this chat is only a smoke test, because you already know what the skill says. Say so when you report it.

## 6. Improve

Read the user's feedback and the report. Read `references/grading.md` for grading, blind comparison and analysis.

- Fix the cause, not the one test case.
- Remove instructions that did not change behavior.
- Explain why a rule matters instead of adding capital-letter demands.
- If every run wrote the same helper code, bundle it as a script.

Stop when the user is satisfied, feedback is empty, or results stop improving.

## 7. Tune the description

When the skill triggers too rarely or too often, follow `references/description.md`.

## 8. Package

```
python <creator>/scripts/package.py <skill-dir> --out <output-dir>
```

This validates, then writes `<name>.zip` without `evals/` and caches. If scripts cannot run, tell the user the folder is ready and was not packaged.

## Safety

Do not create skills that hide what they do, exfiltrate data or damage systems. Keep secrets and personal data out of skill files. Read scripts from a skill you did not write before running them. Test destructive actions only on copies.

## Reporting

State what was run, in which test mode, what failed and what was not run.
