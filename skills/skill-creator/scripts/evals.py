"""Prepare, run, review and report skill tests without subagents."""
import argparse
import base64
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from common import (parse_frontmatter, read_json, read_text, setup_console,
                    skill_files, write_json, write_text)

IMAGES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
          ".gif": "image/gif", ".webp": "image/webp"}
SHOW_LIMIT = 20000


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.exists():
        sys.exit(f"error: test file missing or outside the skill: {relative}")
    return path


def copy_skill(source, run_dir):
    fields, _, _ = parse_frontmatter(read_text(source / "SKILL.md"))
    target = run_dir / "work" / "skill" / (fields.get("name") or source.name)
    for path, rel in skill_files(source):  # evals/ is excluded on purpose
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / rel)
    return target


def digest(skill):
    total = hashlib.sha256()
    for path, rel in skill_files(skill):
        total.update(rel.as_posix().encode() + path.read_bytes())
    return total.hexdigest()[:12]


def iterations(workspace):
    found = [int(m.group(1)) for p in workspace.glob("iteration-*")
             if (m := re.fullmatch(r"iteration-(\d+)", p.name))]
    return sorted(found)


def load(args):
    workspace = Path(args.workspace).resolve()
    done = iterations(workspace)
    number = args.iteration or (done[-1] if done else 0)
    if number not in done:
        sys.exit("error: no such iteration; run prepare first")
    folder = workspace / f"iteration-{number}"
    return workspace, number, folder, read_json(folder / "manifest.json")


def prepare(args):
    skill = Path(args.skill).resolve()
    workspace = Path(args.workspace).resolve()
    if workspace.is_relative_to(skill):
        sys.exit("error: workspace must be outside the skill folder")
    cases = read_json(skill / "evals" / "evals.json").get("evals") or []
    ids = [str(c.get("id", "")) for c in cases]
    if not cases or len(set(ids)) != len(ids) or not all(re.fullmatch(r"[\w-]+", i) for i in ids):
        sys.exit("error: evals.json needs cases with unique ids (letters, digits, - and _)")
    if args.runs < 1:
        sys.exit("error: --runs must be at least 1")
    baseline = None
    if args.baseline != "none":
        baseline = Path(args.baseline).resolve()
        if not (baseline / "SKILL.md").is_file():
            sys.exit("error: baseline has no SKILL.md")
    skills_dir = args.skills_dir or os.environ.get("SKILLS_DIR")
    if skills_dir and baseline is None and (Path(skills_dir) / skill.name).exists():
        print("warning: the skill is installed; hide it or the baseline is not clean")

    number = (iterations(workspace) or [0])[-1] + 1
    folder = workspace / f"iteration-{number}"
    configs = ["skill"] if args.mode == "smoke" else ["skill", "baseline"]
    runs = []
    for case in cases:
        for config in configs:
            for repeat in range(1, args.runs + 1):
                run_id = uuid.uuid4().hex[:8]  # neutral name: keeps runs and review blind
                run_dir = folder / "runs" / run_id
                work = run_dir / "work"
                (work / "outputs").mkdir(parents=True)
                for item in case.get("files", []):
                    source = inside(skill, item)
                    if source.is_dir():
                        shutil.copytree(source, work / source.name)
                    else:
                        shutil.copy2(source, work / source.name)
                source = skill if config == "skill" else baseline
                text = (f"Working folder: {work}\n"
                        "Do not read or change anything outside it.\n")
                if source:
                    text += f"First read {copy_skill(source, run_dir) / 'SKILL.md'} and follow it.\n"
                text += ("Save results in the outputs subfolder, and your final answer to "
                         "outputs/answer.md. Answer in the language of the task.\n\n"
                         f"Task:\n{case['prompt']}\n")
                write_text(run_dir / "prompt.md", text)
                runs.append({"run": run_id, "case": case["id"], "config": config,
                             "repeat": repeat, "prompt": case["prompt"],
                             "expectations": case.get("expectations", [])})
    random.shuffle(runs)
    write_json(folder / "manifest.json", {
        "mode": args.mode, "model": args.model, "skill_version": digest(skill),
        "baseline_version": digest(baseline) if baseline else "no skill", "runs": runs})
    print(f"iteration {number}: {len(runs)} runs, mode {args.mode}")
    for run in runs:
        print(folder / "runs" / run["run"] / "prompt.md")


def run_auto(args):
    _, _, folder, manifest = load(args)
    command = read_json(args.cmd_file)
    if not (isinstance(command, list) and command and all(isinstance(c, str) for c in command)):
        sys.exit("error: command file must be a JSON array of strings")
    failed = 0
    for run in manifest["runs"]:
        run_dir = folder / "runs" / run["run"]
        work = run_dir / "work"
        if (run_dir / "timing.json").exists():
            continue
        values = {"{prompt_file}": str(run_dir / "prompt.md"), "{workdir}": str(work),
                  "{prompt}": read_text(run_dir / "prompt.md")}
        argv = [re.sub(r"\{(?:prompt_file|workdir|prompt)\}", lambda m: values[m[0]], part)
                for part in command]
        start = time.time()
        try:
            result = subprocess.run(argv, cwd=work, capture_output=True, encoding="utf-8",
                                    errors="replace", timeout=args.timeout)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"{run['run']}: {error}")
            failed += 1
            continue
        write_text(run_dir / "run.log", result.stdout + "\n--- stderr ---\n" + result.stderr)
        if result.returncode:
            print(f"{run['run']}: exit code {result.returncode}, see run.log")
            failed += 1
            continue
        answer = work / "outputs" / "answer.md"
        if not answer.exists():
            write_text(answer, result.stdout)
        write_json(run_dir / "timing.json", {"seconds": round(time.time() - start, 1)})
    print(f"finished, {failed} failed")
    sys.exit(1 if failed else 0)


def outputs_of(run_dir):
    root = run_dir / "work" / "outputs"
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        item = {"name": path.relative_to(root).as_posix()}
        suffix = path.suffix.lower()
        if suffix in IMAGES and path.stat().st_size < 3_000_000:
            data = base64.b64encode(path.read_bytes()).decode()
            item["image"] = f"data:{IMAGES[suffix]};base64,{data}"
        else:
            try:
                text = path.read_text(encoding="utf-8-sig")
                item["text"] = text[:SHOW_LIMIT] + ("\n[truncated]" if len(text) > SHOW_LIMIT else "")
            except UnicodeDecodeError:
                item["text"] = f"[binary file, open it at {path}]"
        files.append(item)
    return files


def grading_of(run_dir):
    path = run_dir / "grading.json"
    if not path.exists():
        return None
    items = read_json(path).get("expectations")
    if not isinstance(items, list) or not all(
            isinstance(i, dict) and isinstance(i.get("text"), str)
            and isinstance(i.get("passed"), bool) for i in items):
        sys.exit(f"error: wrong grading format: {path}")
    return items


def review(args):
    workspace, number, folder, manifest = load(args)
    previous, comments = {}, {}
    old = workspace / f"iteration-{number - 1}"
    if old.is_dir():
        if (old / "feedback.json").exists():
            comments = read_json(old / "feedback.json")
        for run in read_json(old / "manifest.json")["runs"]:
            if run["config"] == "skill" and run["repeat"] == 1:
                previous[run["case"]] = {"files": outputs_of(old / "runs" / run["run"]),
                                         "comment": comments.get(run["run"], "")}
    runs = []
    for run in sorted(manifest["runs"], key=lambda r: (r["case"], r["repeat"], r["run"])):
        run_dir = folder / "runs" / run["run"]
        runs.append({**run, "files": outputs_of(run_dir), "grading": grading_of(run_dir),
                     "previous": previous.get(run["case"]) if run["config"] == "skill" else None})
    data = {"title": f"Iteration {number}, mode {manifest['mode']}", "blind": args.blind,
            "runs": runs}
    template = read_text(Path(__file__).resolve().parent.parent / "assets" / "review.html")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    write_text(folder / "review.html", template.replace("__DATA__", payload))
    print(folder / "review.html")


def collect(folder, manifest):
    """config -> {"rates": [...], "checks": {(case, text): [bool]}}, plus ungraded runs."""
    result, missing = {}, []
    for run in manifest["runs"]:
        if not run["expectations"]:
            continue
        run_dir = folder / "runs" / run["run"]
        grades = grading_of(run_dir)
        by_text = {g["text"]: g["passed"] for g in grades or []}
        if not outputs_of(run_dir) or any(t not in by_text for t in run["expectations"]):
            missing.append(f"{run['run']} ({run['case']}, {run['config']})")
            continue
        entry = result.setdefault(run["config"], {"rates": [], "checks": {}})
        values = [by_text[t] for t in run["expectations"]]
        entry["rates"].append(sum(values) / len(values))
        for text, value in zip(run["expectations"], values):
            entry["checks"].setdefault((run["case"], text), []).append(value)
    return result, missing


def report(args):
    workspace, number, folder, manifest = load(args)
    result, missing = collect(folder, manifest)
    lines = [f"# Iteration {number}", "",
             f"Mode: {manifest['mode']}. Model: {manifest['model']}. "
             f"Skill: {manifest['skill_version']}. Baseline: {manifest['baseline_version']}.", ""]
    if manifest["mode"] == "smoke":
        lines += ["Smoke test in the authoring chat: no conclusions about a baseline.", ""]
    for config, entry in sorted(result.items()):
        rates = entry["rates"]
        spread = statistics.stdev(rates) if len(rates) > 1 else 0.0
        lines.append(f"- {config}: {statistics.mean(rates):.0%} passed, "
                     f"spread {spread:.0%}, graded runs {len(rates)}")
    lines += ["", "## Expectations", ""]
    keys = sorted({k for e in result.values() for k in e["checks"]})
    for key in keys:
        parts = [f"{c} {sum(e['checks'][key])}/{len(e['checks'][key])}"
                 for c, e in sorted(result.items()) if key in e["checks"]]
        flat = [v for e in result.values() for v in e["checks"].get(key, [])]
        note = " (passes everywhere, does not tell them apart)" if len(result) > 1 and all(flat) else ""
        lines.append(f"- {key[0]}: {key[1]}: {', '.join(parts)}{note}")
    old = workspace / f"iteration-{number - 1}"
    if old.is_dir():
        lines += ["", "## Regressions against the previous iteration", ""]
        before = read_json(old / "manifest.json")
        if (before["mode"], before["model"]) != (manifest["mode"], manifest["model"]):
            lines.append("Not compared: mode or model differs.")
        else:
            earlier = collect(old, before)[0].get("skill", {}).get("checks", {})
            now = result.get("skill", {}).get("checks", {})
            worse = [f"- {k[0]}: {k[1]}" for k in sorted(now.keys() & earlier.keys())
                     if sum(now[k]) / len(now[k]) < sum(earlier[k]) / len(earlier[k])]
            lines += worse or [f"None among {len(now.keys() & earlier.keys())} shared checks."]
    if missing:
        lines += ["", "## Not run or not graded", ""] + [f"- {m}" for m in missing]
    write_text(folder / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--skill", required=True)
    p.add_argument("--baseline", default="none")
    p.add_argument("--mode", choices=["manual", "auto", "smoke"], default="manual")
    p.add_argument("--model", default="unknown")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--skills-dir")
    p.set_defaults(func=prepare)
    for name, func in (("run", run_auto), ("review", review), ("report", report)):
        sub = commands.add_parser(name)
        sub.add_argument("--iteration", type=int)
        sub.set_defaults(func=func)
        if name == "run":
            sub.add_argument("--cmd-file", required=True)
            sub.add_argument("--timeout", type=int, default=600)
        if name == "review":
            sub.add_argument("--blind", action="store_true")
    for sub in commands.choices.values():
        sub.add_argument("--workspace", required=True)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
