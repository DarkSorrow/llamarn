#!/usr/bin/env python3
"""Compares two versions on the phones both were measured on.

  perf/compare.py 0.13.0 next

Fails when something got more than 15 % slower, or an answer or transcript changed. Dialogs: next-dialogs. A changed text is not
always worse: read both, and say so in the release notes. Phones differ by a few percent from run to run.
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT = 0.15
MORE_IS_BETTER = ("read_per_s", "write_per_s", "times_real_time")
LESS_IS_BETTER = ("first_word_s", "all_s", "speech_s", "load_s", "cpu_load", "joules")
# Differences this small are chance, whatever the percentage.
TOO_SMALL = {"first_word_s": 0.1, "all_s": 0.3, "speech_s": 0.1, "load_s": 0.5, "cpu_load": 0.2, "joules": 2}


def values(row):
    """Every number and text of a case, the turns of a chat one by one."""
    flat = {key: value for key, value in row.items() if key not in ("case", "turns", "texts")}
    for i, turn in enumerate(row.get("turns", []), 1):
        flat.update({f"{key} {i}": value for key, value in turn.items()})
    flat.update({f"text {name}": text for name, text in row.get("texts", {}).items()})
    return flat


def compare(old, new):
    problems, lines = [], []
    for phone in sorted(old.keys() & new.keys()):
        lines.append(phone)
        models = [side[phone].get("chat_model") for side in (old, new)]
        if models[0] != models[1]:
            problems.append(f"{phone}: not the same model, {models[0]} and {models[1]}")
            continue
        before = {row["case"]: values(row) for row in old[phone]["cases"]}
        after = {row["case"]: values(row) for row in new[phone]["cases"]}
        for case in before.keys() - after.keys():
            problems.append(f"{phone}, {case}: not measured any more")
        for case in (name for name in before if name in after):
            ran = [side[case].get("backend") for side in (before, after)]
            if all(ran) and ran[0] != ran[1]:
                problems.append(f"{phone}, {case}: ran on {ran[1]}, before on {ran[0]}")
            for key, was in before[case].items():
                now, kind = after[case].get(key), key.split(" ")[0]
                if kind == "text":
                    if was != now:
                        problems.append(f"{phone}, {case}, {key}:\n    was {was}\n    now {now}")
                    continue
                if kind == "right":
                    if was and not now:
                        problems.append(f"{phone}, {case}, turn {key.split(' ')[1]}: was right, is wrong now")
                    continue
                if not was or not now or kind not in MORE_IS_BETTER + LESS_IS_BETTER:
                    continue
                change = now / was - 1
                lines.append(f"  {case:11} {key:16} {was:>8} -> {now:<8} {change:+.0%}")
                worse = -change if kind in MORE_IS_BETTER else change
                if worse > LIMIT and abs(now - was) > TOO_SMALL.get(kind, 0):
                    problems.append(f"{phone}, {case}, {key}: {was} -> {now} ({change:+.0%})")
    return lines, problems


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    old, new = (json.loads((RESULTS / f"{version}.json").read_text()) for version in sys.argv[1:])
    lines, problems = compare(old, new)
    if not lines:
        sys.exit("no phone was measured with both versions")
    print("\n".join(lines))
    if problems:
        sys.exit("\nLook at these:\n" + "\n".join(problems))
    print("\nNothing got worse.")


if __name__ == "__main__":
    main()
