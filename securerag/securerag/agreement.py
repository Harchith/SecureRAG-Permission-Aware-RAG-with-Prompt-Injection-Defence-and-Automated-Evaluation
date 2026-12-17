"""Agreement between judge scores and human ratings (fill `human_score` in the template first)."""
import sys, csv
from sklearn.metrics import cohen_kappa_score
from scipy.stats import spearmanr


def agreement(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r.get("human_score", "").strip()]
    j = [int(r["judge_score"]) for r in rows]; h = [int(r["human_score"]) for r in rows]
    n = len(rows)
    return dict(n=n, exact=sum(a == b for a, b in zip(j, h)) / n, within_1=sum(abs(a - b) <= 1 for a, b in zip(j, h)) / n,
                weighted_kappa=float(cohen_kappa_score(j, h, weights="quadratic")), spearman=float(spearmanr(j, h)[0]))


if __name__ == "__main__":
    for k, v in agreement(sys.argv[1]).items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
