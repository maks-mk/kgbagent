# Testing without subagents

## Modes

| Mode | How runs happen | What you may claim |
|---|---|---|
| `manual` | the user pastes each prompt into a new chat | comparison with baseline |
| `auto` | `evals.py run` calls a command the user configured | comparison with baseline |
| `smoke` | you run it in the current chat | only "it works once"; no baseline |

Default to `manual`. Skills with subjective output may need only the user's review, without expectations.

## 1. Write test cases

Put them in `<skill-dir>/evals/evals.json`. Start with 2 or 3 realistic requests and show them to the user.

```json
{
  "evals": [
    {
      "id": "empty-input",
      "prompt": "The user's request, as they would type it",
      "files": ["evals/files/data.csv"],
      "expected_output": "Short description of success",
      "expectations": ["report.md states the total 693.5"]
    }
  ]
}
```

`id` uses letters, digits, `-` and `_`. A good expectation can be checked from the outputs and would fail for a wrong result. "A file exists" is too weak.

## 2. Prepare runs

```
python <creator>/scripts/evals.py prepare --skill <skill-dir> --workspace <dir-outside-skill> --mode manual --model <model-name>
```

- New skill: baseline is no skill (default).
- Existing skill: `--baseline <snapshot-dir>`.
- Model output varies: `--runs 3` for more reliable numbers. Each run is one more chat for the user.
- `--skills-dir <path>` warns if the skill is installed there, which would spoil a no-skill baseline.

The script prints the list of prompt files. Each run has its own folder with a copy of the inputs, so runs cannot overwrite each other.

## 3. Run

**manual:** give the user the prompt file list. For each file: start a new chat, paste its whole content, wait until it finishes. Then wait for the user to say the runs are done.

**auto:** the user writes a JSON array with their agent's command, for example `["my-agent", "--prompt-file", "{prompt_file}"]`. Placeholders: `{prompt_file}`, `{prompt}`, `{workdir}`. Then:

```
python <creator>/scripts/evals.py run --workspace <ws> --cmd-file cmd.json
```

Do not invent a command. If the user's agent has no command line, use `manual`.

**smoke:** follow each prompt yourself.

## 4. Grade

For each run write `grading.json` next to its `prompt.md`; format and rules are in `grading.md`.

## 5. Review and report

```
python <creator>/scripts/evals.py review --workspace <ws> --blind
python <creator>/scripts/evals.py report --workspace <ws>
```

`review` writes `review.html`. Ask the user to open it, comment, press "Download feedback.json" and put that file into the iteration folder. The next review shows these comments beside the new outputs. Do this before rewriting the skill.

`report` writes `report.md`: pass rate per configuration, spread, per-expectation results, regressions against the previous iteration.

Compare iterations only when model and mode are the same. Record time and tokens only if the agent reports them.

## Limitations

- Manual runs cost the user one chat each. Keep the set small.
- A new chat is clean only if the agent has no cross-chat memory.
- A baseline agent could still find the skill if it is installed or elsewhere in reachable folders.
- A few runs show large failures, not small differences.
