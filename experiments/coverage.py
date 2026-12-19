"""Descriptive coverage of existing B3 switches. No fitting or model selection.

Rows U and D share the same reference policy A. All oracle quantities use
realized development costs and are bounds for restricted decisions only.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "reports/cv/oof.csv"
DEFAULT_OUT = ROOT / "reports/strength/coverage.csv"


def check(condition, error):
    if not condition:
        raise ValueError(error)


def describe(path):
    with OOF.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 6570, "Expected complete B3 development rows")
    with np.load(path, allow_pickle=False) as data:
        for key in ("trace_id", "source", "ratio"):
            np.testing.assert_array_equal(data[key], [v[key] for v in rows])
        pp, risk = data["pp"], data["risk"]
    check(pp.shape == risk.shape == (len(rows), 18), "Development shape mismatch")
    check(np.isfinite(pp).all() and np.isfinite(risk).all(), "Non-finite values")
    check((pp.min(1) == 0).all(), "Expected non-negative excess costs")
    n = len(rows)
    i = np.arange(n)
    # Published argmin tie breaking prefers the smallest index.
    ordered = np.argsort(risk, axis=1, kind="stable")
    ordered_pp = np.take_along_axis(pp, ordered, axis=1)

    def chosen(model):
        action = np.array([int(v[model+"_action"]) for v in rows])
        check(((action >= 0) & (action < 18)).all(), "Bad action")
        np.testing.assert_allclose(pp[i, action], [float(v[model+"_pp"]) for v in rows],
                                   atol=1e-12, rtol=0)
        return action

    a = chosen("A")
    np.testing.assert_array_equal(a, ordered[:, 0])
    base = pp[i, a]
    high = base >= 1.
    result = []
    for model in ("U", "D"):
        new = chosen(model)
        change = a != new
        gain = base - pp[i, new]
        harm = np.maximum(-gain, 0.)
        severe = harm >= 1.
        ranks = 1 + (ordered == new[:, None]).argmax(1)
        counts = np.bincount(ranks[change], minlength=19)
        check(counts[1] == 0 and counts.sum() == change.sum(), "Invalid switch ranks")
        # A perfect gate can only accept or reject the proposed switch.
        best_gate_gain = np.maximum(gain, 0.).mean()
        np.testing.assert_allclose(base.mean() - best_gate_gain,
                                   np.minimum(base, pp[i, new]).mean())
        result.append(dict(
            model=model, contexts=n, baseline_pp=base.mean(),
            baseline_ge1_count=high.sum(),
            baseline_ge1_regret_share=base[high].sum()/base.sum(),
            switches=change.sum(), switches_on_baseline_ge1=(change & high).sum(),
            covered_ge1_regret_share=base[high & change].sum()/base[high].sum(),
            switch_risk_rank_counts="|".join(f"{k}={counts[k]}" for k in range(2,19) if counts[k]),
            improved=(gain > 0).sum(), worsened=(harm > 0).sum(),
            harm_ge1_count=severe.sum(), harm_ge1_loss_share=harm[severe].sum()/harm.sum(),
            actual_gain_pp=gain.mean(), oracle_gate_gain_pp=best_gate_gain,
            oracle_gate_regret_reduction_share=best_gate_gain/base.mean(),
            oracle_top2_pp=ordered_pp[:, :2].min(1).mean(),
            oracle_top3_pp=ordered_pp[:, :3].min(1).mean(),
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="B3 development_inputs.npz")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = describe(args.input)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
