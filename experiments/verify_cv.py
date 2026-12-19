"""Audit the out-of-fold predictions using only the Python standard library.

Run python3 experiments/verify_cv.py from a checkout. This checks the split,
decisions and point estimates without raw traces, refits or bootstrapping.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "reports" / "cv"
MODELS = ("A", "B", "C", "D", "U", "V")
RATIOS = ("0.001", "0.1")
FOLDS = range(1, 6)
SOURCES = {
    "Alibaba": 442, "CloudPhysics": 83, "MSR": 11, "Meta CDN": 2,
    "Meta KV": 4, "Meta Storage": 4, "Tencent CBS": 2696,
    "Tencent Photo": 1, "Twitter": 40, "Wikimedia CDN": 2,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_mean(row, field, expected):
    actual = float(row[field])
    require(math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10),
            f"{field} expected {expected:.12g}, found {actual:.12g} in {row}")


def audit(rows, summary, contrasts):
    paired = defaultdict(dict)
    meta = {}
    for row in rows:
        trace, ratio = row["trace_id"], row["ratio"]
        source, fold = row["source"], int(row["fold"])
        require(trace and ratio in RATIOS and fold in FOLDS, f"Bad key {trace}/{ratio}/{fold}")
        require(meta.setdefault(trace, (source, fold)) == (source, fold),
                f"Inconsistent source or split for {trace}")
        require(ratio not in paired[trace], f"Duplicate {trace}/{ratio}")
        by_action = {}
        scores = {}
        for model in MODELS:
            action, pp = int(row[model + "_action"]), float(row[model + "_pp"])
            require(0 <= action < 18 and 0 <= pp <= 100, f"Bad decision {trace}/{ratio}/{model}")
            require(by_action.setdefault(action, pp) == pp, f"Conflicting costs {trace}/{ratio}/{action}")
            scores[model] = (action, pp)
        paired[trace][ratio] = scores

    require(len(paired) == 3285 and len(rows) == 6570, "Incomplete development cohort")
    require(all(set(group) == set(RATIOS) for group in paired.values()), "Unpaired capacities")
    require(Counter(s for s, _ in meta.values()) == SOURCES, "Unexpected source counts")
    folds = Counter(f for _, f in meta.values())
    require(all(folds[f] == 657 for f in FOLDS), f"Unexpected fold sizes {folds}")
    groups = Counter(meta.values())
    for source in SOURCES:
        sizes = [groups[source, f] for f in FOLDS]
        require(max(sizes) - min(sizes) <= 1, f"Unbalanced source {source}: {sizes}")

    for i, name in enumerate(sorted(meta, key=lambda k: (meta[k][0], k))):
        require(meta[name][1] == i%5+1, f"Incorrect fold for {name}")

    contexts = [pair[ratio] for pair in paired.values() for ratio in RATIOS]
    totals = [row for row in summary if row["scope"] == "all"]
    require(Counter(row["model"] for row in totals) == Counter(MODELS), "Expected six model summaries")
    for row in totals:
        model = row["model"]
        costs = [ctx[model][1] for ctx in contexts]
        check_mean(row, "mean_pp", math.fsum(costs) / len(costs))
        require(costs.count(0) == int(row["optimal"]), f"Optimal count mismatch for {model}")

    comparisons = [row for row in contrasts if row["scope"] == "all"]
    require(len(comparisons) == 9, "Expected nine overall comparisons")
    seen = set()
    for row in comparisons:
        a, b = row["first"], row["second"]
        require(a in MODELS and b in MODELS and a != b and (a, b) not in seen,
                f"Bad comparison {a}/{b}")
        seen.add((a, b))
        deltas = [ctx[a][1] - ctx[b][1] for ctx in contexts]
        gains = [(u + v) / 2 for u, v in zip(deltas[::2], deltas[1::2])]
        check_mean(row, "gain_pp", math.fsum(gains) / len(gains))
        # Both capacities share the same request count. Allow only floating
        # point round-off when opposite changes cancel within a trace.
        wins = sum(v > 1e-12 for v in gains)
        losses = sum(v < -1e-12 for v in gains)
        expected = dict(
            wins=wins, losses=losses, ties=len(gains) - wins - losses,
            changes=sum(ctx[a][0] != ctx[b][0] for ctx in contexts),
            beneficial=sum(v > 0 for v in deltas), harmful=sum(v < 0 for v in deltas),
        )
        for key, count in expected.items():
            require(int(row[key]) == count, f"{a}/{b} {key}: expected {count}, found {row[key]}")


    require(seen == {tuple(k) for k in ("AB","AC","AD","BD","CD","AU","AV","VD","UD")},
            "Comparison set differs from the protocol")


def verify_overlap(rows):
    actual = next(r for r in load("overlap.csv") if r["scope"] == "all")
    a, b, d = (key + "_action" for key in "ABD")
    for key, condition in {
        "same_new_choice": lambda r: r[a] != r[d] == r[b],
        "bias_keeps_original": lambda r: r[d] != r[a] == r[b],
        "bias_picks_third": lambda r: len({r[a], r[b], r[d]}) == 3,
        "bias_only_switch": lambda r: r[d] == r[a] != r[b],
    }.items():
        require(int(actual[key]) == sum(condition(r) for r in rows), "Overlap mismatch for "+key)


if __name__ == "__main__":
    manifest = json.loads((REPORT/"manifest.json").read_text())
    for name, digest in manifest["files"].items():
        require(hashlib.sha256((REPORT/name).read_bytes()).hexdigest() == digest, "File mismatch: "+name)
    verify_overlap(load("oof.csv"))
    audit(load("oof.csv"), load("summary.csv"), load("contrasts.csv"))
    print("OK: 3,285 traces, 6,570 contexts, 5 folds, 6 models and 9 paired comparisons.")
