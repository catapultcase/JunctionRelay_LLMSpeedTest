#!/usr/bin/env python3
"""summary.py <results dir> <box> <stamp> <ids,comma>  - the ladder as a table, from the
results JSONs written since <stamp>."""
import json, sys, glob, os, collections


def suite_versions(rows):
    """Every distinct suite_version the rows carry, in first-seen order."""
    vers = []
    for r in rows:
        try: v = json.loads(r.get("configJson") or "{}").get("suite_version") or ""
        except ValueError: v = ""
        if v and v not in vers: vers.append(v)
    return vers


def version_label(rows):
    """The table's suite version, or a mixed-version warning: numbers compare only within one."""
    vers = suite_versions(rows)
    if len(vers) <= 1:
        return f"suite v{vers[0] if vers else '?'}"
    return "suite versions " + ", ".join(f"v{v}" for v in vers) + " (MIXED - compare only within one)"


def main(argv):
    d, box, stamp, models = argv[1:5]
    rows = []; unsub = 0
    for f in sorted(glob.glob(f"{d}/{box}_*.json")):
        if os.path.basename(f)[len(box) + 1:-5] < stamp: continue
        j = json.load(open(f)); rows += j.get("rows", []); unsub += len(j.get("unsubmitted", []))
    cell = collections.defaultdict(dict)
    for r in rows: cell[(r["model"], r["scenario"])][r["metric"]] = r["value"]
    rungs = ["4k", "16k", "32k", "64k", "128k", "256k"]
    # The concurrency rung is named by the depth the run chose (v5: 32k_x4, 4K floor) - show what
    # the rows carry, and fall back to the v4 name for old results.
    conc = sorted({scen for (_m, scen) in cell if "_x" in scen})
    rungs += conc or ["4k_x4"]
    print(f"{version_label(rows)} on {box}, {stamp}: {len(rows)} rows, {unsub} failed to post\n")
    print(f"{'model':42}" + "".join(f"{r:>18}" for r in rungs))
    print(f"{'':42}" + "".join(f"{('each / total' if '_x' in r else 'pp / tok/s / ttft'):>18}" for r in rungs))
    for m in models.split(","):
        line = f"{m:42}"
        for r in rungs:
            c = cell.get((m, r), {})
            f = lambda k, fmt: (fmt % c[k]) if k in c else "-"
            if "_x" in r: s = f"{f('gen_tok_s', '%.1f')} / {f('gen_tok_s_aggregate', '%.0f')}" if c else "-"
            else: s = f"{f('prompt_tok_s', '%.0f')} / {f('gen_tok_s', '%.1f')} / {f('ttft_s', '%.0fs')}" if c else "-"
            line += f"{s:>18}"
        print(line)


if __name__ == "__main__":
    main(sys.argv)
