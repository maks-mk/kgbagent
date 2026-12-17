# Writing a skill

## Layout

```
my-skill/
  SKILL.md       required
  scripts/       code for deterministic or repeated work
  references/    detail read only when needed
  assets/        templates and files used in the output
  evals/         tests, not packaged
```

Create only what the skill needs.

## Frontmatter

`name` and `description` are required. The description is all the agent sees when choosing a skill, so it says both what the skill does and when to use it, in the words users really type, including their language. Name the nearby cases it covers. Do not stretch it to cases it does not cover.

Quote a value that contains a colon followed by a space.

## Progressive disclosure

1. Name and description: always loaded.
2. SKILL.md body: loaded when the skill is chosen. Keep it under 500 lines.
3. Other files: loaded on demand. Link each from SKILL.md and say when to read it.

For variants, use one reference file per variant (one per cloud, per format, per database) and put the selection rule in SKILL.md. Give reference files over 300 lines a table of contents. If the loader truncates output, keep every file under that limit.

## Instructions

- Use the imperative.
- Give the reason behind rules that are not obvious.
- Name actions ("read the file", "run the script"), not one product's tool names.
- For anything optional (network, a CLI, a library), say what to do without it.
- Show an exact template when the output format matters, and one short example when it is easier than describing.
- Do not explain what a capable model already knows.

## Scripts

Prefer Python with the standard library. Make them work on Windows and Linux: `pathlib`, explicit `encoding="utf-8"`, arguments instead of editing the source, non-zero exit code on failure, short output.

## Examples by type

- **DevOps** ("check why a service is down"): ordered diagnostic steps in SKILL.md, read-only commands first, confirmation before any change, one reference per platform.
- **Documents** ("make our weekly report"): template in `assets/`, a script that fills or checks it, the required sections listed.
- **Research** ("compare libraries"): source priority, what to record for each claim, output table, how to mark unverified facts.
- **Automation** ("rename and sort exports"): script with a dry-run flag; SKILL.md says to show the dry run first.
