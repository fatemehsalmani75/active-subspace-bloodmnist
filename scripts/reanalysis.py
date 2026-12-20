"""Retrospective re-analysis of Phases 1-5 (docs/spectrum.md, paper Table 4). Uses results/*.csv only.

python scripts/reanalysis.py   prints the table and compares it with results/reanalysis_tests.csv
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

R = Path(__file__).resolve().parents[1] / "results"
KEYS = ["lambda1 clean", "lambda1 random d4", "lambda1 active d4"]


def load():
    p1, p2 = pd.read_csv(R / "phase1_spectrum.csv"), pd.read_csv(R / "phase2_regularization.csv")
    p4, p5 = pd.read_csv(R / "phase4_spectra.csv"), pd.read_csv(R / "phase5_models.csv")
    p4["group"] = p4.dataset + " " + p4.arch
    uap = pd.concat([p1, p2]).set_index("model")["UAP fooling"]
    blood = p5.group.str.startswith("blood")
    p5.loc[blood, "UAP fooling"] = p5.loc[blood, "model"].map(uap)
    d = pd.concat([p4, p5], ignore_index=True)
    return d[d.group != "dermamnist vgg19"]          # base model did not learn


def signflip_p(d):
    s = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return ((s * np.abs(d)).mean(1) >= np.mean(d) - 1e-12).mean()


def amplification_p(d, B=20000, seed=0):
    """Permutation of the training regime within groups; lower A for adversarial training."""
    rng, adv = np.random.default_rng(seed), {"AS fine-tuning", "UAP fine-tuning", "UAT", "PGD-AT"}
    g = [(rankdata(x["lambda1 active d4"] / x["lambda1 clean"]), x.model.isin(adv).values) for _, x in d.groupby("group")]
    stat = lambda fs: np.mean([r[f].mean() - r[~f].mean() for (r, _), f in zip(g, fs)])
    obs = stat([f for _, f in g]); null = [stat([rng.permutation(f) for _, f in g]) for _ in range(B)]
    return (1 + np.sum(np.array(null) <= obs + 1e-12)) / (B + 1)


if __name__ == "__main__":
    d, old = load(), pd.read_csv(R / "reanalysis_tests.csv").set_index(["set", "target"])
    for t in ("AS fooling", "SGD-UAP fooling", "UAP fooling"):
        rho = np.array([[spearmanr(x[k], x[t])[0] for k in KEYS] for _, x in d.groupby("group") if x[t].notna().all()])
        diff = rho[:, 2] - rho[:, 0]
        print(f"{t}: {len(rho)} groups, mean rho clean/random/active {rho.mean(0).round(3)}, "
              f"better/tied/worse {(diff > 1e-9).sum()}/{(abs(diff) < 1e-9).sum()}/{(diff < -1e-9).sum()}, p = {signflip_p(diff):.4f}")
        o = old.loc[("all learned", t)]
        assert np.allclose(rho.mean(0), o[[k + " rho" for k in KEYS]].astype(float), atol=6e-4) and abs(signflip_p(diff) - o.p_signflip) < 1e-4
    ph5 = d[d.group.str.startswith("organ") | d.group.str.contains("phases")]
    print("lower A after adversarial training: Phase 5 p =", round(amplification_p(ph5), 3),
          "| OrganAMNIST only p =", round(amplification_p(d[d.group.str.startswith("organ")]), 4))
