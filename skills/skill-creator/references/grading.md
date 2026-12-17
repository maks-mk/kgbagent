# Grading, comparison, analysis

Grade in a separate new chat when possible. If you grade in the chat where the skill was written, say so in the report.

## grading.json

```json
{
  "expectations": [
    {"text": "report.md states the total 693.5", "passed": true, "evidence": "line 4: Total 693.5"}
  ]
}
```

Copy `text` exactly from the test case; the report matches on it.

- Open the output files. A claim in the answer that work was done is not evidence.
- Pass only with concrete evidence of real success; when unsure, fail.
- Check with a small script where possible.
- Note expectations that a wrong output would also pass, and important outcomes that none covers.

## Blind comparison

Open `review.html` built with `--blind`: variants are labeled A and B in random order. Judge correctness and completeness first, then structure and usability, and pick a winner or a tie before revealing labels. For an independent judge, paste the task and both outputs, without labels, into a new chat.

## Analysis

After a comparison or report, look for:

- expectations that pass with and without the skill: they measure nothing about it;
- expectations that fail in both: the skill misses this, or the check is wrong;
- results that differ between runs: ambiguous instructions or a flaky check;
- instructions the winning run followed and the losing run ignored;
- cost: the skill adds time or length without better results.

Turn each finding into a specific edit, highest impact first.
