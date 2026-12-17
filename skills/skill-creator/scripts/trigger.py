"""Simulate skill selection to tune a description. Subcommands: prepare, score."""
import argparse
import json
import random
import re
import sys
from pathlib import Path

from common import (parse_frontmatter, read_json, read_text, setup_console,
                    write_json, write_text)


def metadata(skill_dir):
    fields, _, errors = parse_frontmatter(read_text(Path(skill_dir) / "SKILL.md"))
    return fields.get("name", ""), fields.get("description", ""), errors


def prepare(args):
    workspace = Path(args.workspace).resolve()
    name, description, errors = metadata(args.skill)
    if errors or not name or not description:
        sys.exit("error: fix the skill frontmatter first")
    queries = read_json(args.queries)
    if not (isinstance(queries, list) and all(
            isinstance(q, dict) and isinstance(q.get("query"), str)
            and isinstance(q.get("should_trigger"), bool) for q in queries)):
        sys.exit("error: queries must be a list of {query, should_trigger}")
    rng = random.Random(42)  # same split in every round
    test = set()
    for label in (True, False):
        group = sorted(q["query"] for q in queries if q["should_trigger"] is label)
        if len(group) < 3:
            sys.exit("error: need at least 3 queries of each kind")
        rng.shuffle(group)
        test.update(group[:max(1, round(len(group) * 0.4))])
    catalog = {name: description}
    if args.skills_dir:
        for main in sorted(Path(args.skills_dir).glob("*/SKILL.md")):
            other, text, _ = metadata(main.parent)
            if other and other != name:
                catalog[other] = text
    number = len(list(workspace.glob("round-*"))) + 1
    folder = workspace / f"round-{number}"
    order = list(queries)
    random.shuffle(order)
    prompt = ["You are choosing skills for user requests. For each request, list the skills "
              "you would read before answering it. Use an empty list if you would just answer "
              "it directly. Treat each request independently. Do not use tools.",
              "", "Available skills:"]
    prompt += [f"- {n}: {d}" for n, d in sorted(catalog.items())]
    prompt += ["", "Requests:"]
    prompt += [f"{i}. {json.dumps(q['query'], ensure_ascii=False)}" for i, q in enumerate(order, 1)]
    prompt += ["", 'Reply with JSON only, for every number: {"1": ["skill-name"], "2": []}']
    write_text(folder / "prompt.md", "\n".join(prompt) + "\n")
    write_json(folder / "key.json", {"skill": name, "description": description, "queries": [
        {**q, "test": q["query"] in test} for q in order]})
    print(folder / "prompt.md")


def score(args):
    workspace = Path(args.workspace).resolve()
    number = len(list(workspace.glob("round-*")))
    if not number:
        sys.exit("error: run prepare first")
    folder = workspace / f"round-{number}"
    key = read_json(folder / "key.json")
    answers = []
    for path in args.answers:
        text = read_text(path)
        found = re.search(r"\{.*\}", text, re.DOTALL)  # tolerate code fences
        try:
            data = json.loads(found.group(0)) if found else None
        except ValueError:
            data = None
        expected = {str(i) for i in range(1, len(key["queries"]) + 1)}
        if not data or set(data) != expected or not all(isinstance(v, list) for v in data.values()):
            sys.exit(f"error: {path}: need a JSON object with a list for every request number")
        answers.append(data)
    totals, failures = {False: [0, 0], True: [0, 0]}, []
    for i, query in enumerate(key["queries"], 1):
        hits = sum(key["skill"] in a[str(i)] for a in answers)
        rate = hits / len(answers)
        correct = (rate >= 0.5) == query["should_trigger"]
        totals[query["test"]][0] += correct
        totals[query["test"]][1] += 1
        if not correct and not query["test"]:
            failures.append(f"  expected {'use' if query['should_trigger'] else 'skip'}, "
                            f"used {hits}/{len(answers)}: {query['query']}")
    result = {"train": totals[False][0] / totals[False][1],
              "test": totals[True][0] / totals[True][1], "description": key["description"]}
    write_json(folder / "score.json", result)
    print(f"round {number}: train {result['train']:.0%}, test {result['test']:.0%}")
    print("\n".join(failures))
    rounds = {int(p.parent.name.split('-')[1]): read_json(p)
              for p in workspace.glob("round-*/score.json")}
    best = max(rounds, key=lambda n: (rounds[n]["test"], rounds[n]["train"], -n))
    print(f"best round so far: {best}: {rounds[best]['description']}")


def main():
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--skill", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--skills-dir")
    p.set_defaults(func=prepare)
    s = commands.add_parser("score")
    s.add_argument("--answers", nargs="+", required=True)
    s.set_defaults(func=score)
    for sub in (p, s):
        sub.add_argument("--workspace", required=True)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
