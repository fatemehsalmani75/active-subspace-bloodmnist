"""Phase 6: replication with more seeds and a new dataset, and an intervention on the mechanism.

python scripts/phase6.py --out DIR            train, measure, then analyse (resumes after an interruption)
python scripts/phase6.py --out DIR --analyse  only the decision and the figures' data
python scripts/phase6.py --out DIR --smoke    tiny synthetic run that checks the pipeline (results mean nothing)

The hypotheses and decision rules are in docs/phase6_protocol.md, committed before the run.
"""
import argparse, copy, itertools, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asnet.attack import as_universal_attack, fooling_rate, predict
from asnet.data import CLASSES, get_datasets, make_loader, subset
from asnet.models import build_model
from asnet.robust import as_perturbation, adv_finetune, pgd_finetune, shifted_penalty_finetune, spectral_finetune, uat_finetune
from asnet.spectrum import input_spectrum, shifted_spectrum
from asnet.uap_baseline import sgd_uap, uap_baseline_torch
from asnet.utils import get_device, set_seed, stack_dataset, train_classifier

# ---------- fixed before the run ----------
PART_A = [("organamnist", a, s) for s in (1, 2) for a in ("resnet18", "vgg19")] + \
         [("octmnist", a, s) for s in (0, 1, 2) for a in ("resnet18", "vgg19")]
DEFENSES = ["AS fine-tuning", "UAT", "PGD-AT", "trace beta=0.1", "trace beta=1"]
ADVERSARIAL = {"AS fine-tuning", "UAT", "PGD-AT"}
PART_B = [(d, a, 3) for d in ("organamnist", "octmnist", "bloodmnist") for a in ("resnet18", "vgg19")]
SHIFTS, BETAS = ["active", "random", "none"], [0.03, 0.1, 0.3]
MAX_VAL_DROP = 0.02          # Part B: a model is admissible if it loses at most 2 points of validation accuracy
MIN_BALANCED_ACC = 0.40      # a setting counts only if its base model learned the task
CFG = dict(size=64, epochs=20, ft_epochs=5, max_train=12000, delta=4.0, refresh=60, pgd_eps=2.0,
           n_attack=200, n_spectrum=2000, uap_iter=10)


class Synthetic(torch.utils.data.Dataset):
    """Class-dependent blobs plus noise; only for --smoke."""
    def __init__(self, n, size, nc, seed):
        g = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, nc, (n,), generator=g)
        proto = torch.randn(nc, 3, size, size, generator=torch.Generator().manual_seed(0)) * 0.3
        self.x = (proto[self.y] + 0.3 * torch.randn(n, 3, size, size, generator=g)).clamp(-1, 1)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]


class Runner:
    def __init__(self, out, smoke=False, models=None, bases=None):
        self.out, self.smoke, self.device = Path(out), smoke, get_device()
        self.models = Path(models) if models else self.out / "models"   # weights; only the CSV rows are needed later
        self.bases = Path(bases) if bases else self.models                # base weights, kept across sessions if possible
        for f in (self.out, self.models, self.bases): f.mkdir(parents=True, exist_ok=True)
        self.cfg = dict(CFG)
        if smoke:
            self.cfg.update(size=32, epochs=2, ft_epochs=1, max_train=96, refresh=3, n_attack=16, n_spectrum=32, uap_iter=1)
        torch.backends.cudnn.benchmark = True
        self._d, self._name = None, None

    def data(self, name):
        if self._name == name:
            return self._d
        c, nc = self.cfg, CLASSES[name]
        if self.smoke:
            aug = train = Synthetic(96, c["size"], nc, 1); val, test = Synthetic(48, c["size"], nc, 2), Synthetic(64, c["size"], nc, 3)
        else:
            aug, _, _ = get_datasets(c["size"], augment=True, name=name)
            train, val, test = get_datasets(c["size"], name=name)
            if len(train) > c["max_train"]:
                aug, train = subset(aug, c["max_train"], seed=7), subset(train, c["max_train"], seed=7)
        Xte, yte = stack_dataset(test, device=self.device)
        self._d = dict(train=train, val=make_loader(val, 256), Xte=Xte, yte=yte, nc=nc,
                       loader=make_loader(aug, 16 if self.smoke else 128, shuffle=True),
                       spec=make_loader(subset(train, c["n_spectrum"], seed=10), 100))
        self._name = name
        return self._d

    def model(self, key, arch, nc, train_fn, folder=None):
        """Load the model if its weights exist, else train and save it. Returns (model, train time, newly trained)."""
        path = (folder or self.models) / ("_".join(map(str, key)).replace(" ", "").replace("=", "") + ".pt")
        m = build_model(arch, nc, self.cfg["size"])
        try:
            ck = torch.load(path, map_location="cpu"); m.load_state_dict(ck["state_dict"])
            return m.to(self.device).eval(), ck["time"], False
        except Exception:      # missing, or a half-written file from an interrupted save
            pass
        t0 = time.time(); m = train_fn(m); t = time.time() - t0
        tmp = path.with_suffix(".tmp")
        try:
            torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "time": t}, tmp); os.replace(tmp, path)
        except OSError as e:   # e.g. a full Google Drive: the run goes on, the weights are just not kept
            print(f"note: could not save {path.name} ({e}); continuing without it", flush=True)
            tmp.unlink(missing_ok=True)
        return m.to(self.device).eval(), t, True

    def base(self, ds, arch, seed):
        d = self.data(ds)
        def fn(m):
            set_seed(seed)
            return train_classifier(m, d["loader"], d["val"], epochs=self.cfg["epochs"], device=self.device, log=lambda *a: None)[0]
        return self.model((ds, arch, "base", seed), arch, d["nc"], fn, folder=self.bases)

    def finetune(self, name, base, d, seed):
        c, m, quiet = self.cfg, copy.deepcopy(base), (lambda *a: None)
        for p in m.parameters(): p.requires_grad_(True)
        set_seed(1000 + seed)
        kw = dict(epochs=c["ft_epochs"], device=self.device, log=quiet)
        if name == "AS fine-tuning":
            Xa, ya = stack_dataset(subset(d["train"], min(100, len(d["train"])), seed=300 + seed), device=self.device)
            return adv_finetune(m, d["loader"], as_perturbation(Xa, ya, c["delta"]), refresh=c["refresh"], **kw)[0]
        if name == "UAT":
            return uat_finetune(m, d["loader"], c["delta"], **kw)[0]
        if name == "PGD-AT":
            return pgd_finetune(m, d["loader"], c["pgd_eps"], **kw)[0]
        if name.startswith("trace"):
            return spectral_finetune(m, d["loader"], float(name.split("=")[1]), mode="trace", **kw)[0]
        shift, beta = name.split(" beta=")
        return shifted_penalty_finetune(m, d["loader"], float(beta), c["delta"], shift=shift, **kw)[0]

    def measure(self, m, d, seed, v_base=None, with_uap=True):
        c, dev = self.cfg, self.device
        for p in m.parameters(): p.requires_grad_(False)
        pred, yte = predict(m, d["Xte"]), d["yte"]
        per = [(pred[yte == k] == k).float().mean().item() for k in range(d["nc"]) if (yte == k).any()]
        val = np.mean([(m(x.to(dev)).argmax(1).cpu() == y).float().mean().item() * len(y) for x, y in d["val"]]) * len(d["val"]) / len(d["val"].dataset)
        Xs, ys = stack_dataset(subset(d["train"], c["n_attack"], seed=500 + seed), device=dev)
        fool = lambda v: fooling_rate(m, d["Xte"], v, pred)
        v_as = as_universal_attack(m, Xs, ys, delta=c["delta"], seed=seed, log=lambda *a: None).v
        clean = input_spectrum(m, d["spec"], device=dev, return_top_vector=True)
        act = shifted_spectrum(m, d["spec"], c["delta"], "active", u1=clean["u1"], device=dev)
        rnd = shifted_spectrum(m, d["spec"], c["delta"], "random", device=dev)
        row = {"clean acc": (pred == yte).float().mean().item(), "balanced acc": float(np.mean(per)), "val acc": float(val),
               "AS fooling": fool(v_as),
               "SGD-UAP fooling": fool(sgd_uap(m, Xs, ys, delta=c["delta"], seed=seed)),
               "UAP fooling": fool(uap_baseline_torch(m, Xs, d["nc"], delta=c["delta"], seed=seed, max_iter=c["uap_iter"])) if with_uap else np.nan,
               "transfer fooling": fool(v_base) if v_base is not None else np.nan,   # v built on the base model
               "lambda1 clean": clean["lambda1"], "trace clean": clean["trace"],
               "lambda1 active d4": act["lambda1"], "trace active d4": act["trace"],
               "lambda1 random d4": rnd["lambda1"], "trace random d4": rnd["trace"]}
        return row, v_as

    def run(self, part, settings, names):
        csv = self.out / f"phase6_{part}.csv"
        rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
        done = {(r["dataset"], r["arch"], r["seed"], r["model"]) for r in rows}
        for ds, arch, seed in settings:
            if all((ds, arch, seed, n) in done for n in ["none (base)"] + names):
                continue
            d = self.data(ds)
            base, tb, new_base = self.base(ds, arch, seed)
            fp = base_fingerprint(base, d["Xte"])
            mine = [r for r in rows if (r["dataset"], r["arch"], r["seed"]) == (ds, arch, seed)]
            if new_base and mine:
                # Every model of a block must come from the same base. The base weights of this block were lost
                # (a disconnect), so its finished rows are set aside, not deleted, and the whole block is redone.
                old = self.out / f"phase6_{part}_set_aside.csv"
                pd.concat(([pd.read_csv(old)] if old.exists() else []) + [pd.DataFrame(mine)]).to_csv(old, index=False)
                rows = [r for r in rows if r not in mine]
                done = {(r["dataset"], r["arch"], r["seed"], r["model"]) for r in rows}
                for f in self.models.glob(f"{ds}_{arch}_*_{seed}.pt"):
                    if "_base_" not in f.name: f.unlink()
                print(f"[{part}] {ds} {arch} s{seed}: base model retrained, so its {len(mine)} earlier rows were moved "
                      f"to {old.name} and the block is redone", flush=True)
            base_copy = copy.deepcopy(base)
            row, v_base = self.measure(base, d, seed, with_uap=part == "A" and (ds, arch, seed, "none (base)") not in done)
            for name in ["none (base)"] + names:
                if (ds, arch, seed, name) in done:
                    continue
                if name != "none (base)":
                    m, t, _ = self.model((ds, arch, name, seed), arch, d["nc"], lambda _: self.finetune(name, base_copy, d, seed))
                    row, _ = self.measure(m, d, seed, v_base, with_uap=part == "A")
                    del m
                else:
                    t = tb
                rows.append({"dataset": ds, "arch": arch, "seed": seed, "model": name, "base id": fp, "train time (s)": t, **row})
                tmp = csv.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, csv)
                print(f"[{part}] {ds} {arch} s{seed} {name}: acc {row['clean acc']:.3f} AS {row['AS fooling']:.3f} "
                      f"SGD {row['SGD-UAP fooling']:.3f} A {row['lambda1 active d4'] / row['lambda1 clean']:.1f}", flush=True)
                if self.device.startswith("cuda"): torch.cuda.empty_cache()


def base_fingerprint(m, X):
    """Short hash of the base model's test predictions; all rows of a block must carry the same one."""
    import hashlib
    return hashlib.sha1(predict(m, X).cpu().numpy().astype("int8").tobytes()).hexdigest()[:10]


# ---------- decision ----------

def rank_corr(a, b):
    """Spearman rho; 0 when one side is constant (no ranking information)."""
    return 0.0 if a.nunique() < 2 or b.nunique() < 2 else float(spearmanr(a, b)[0])


def signflip_p(d):
    """Exact one-sided sign-flip test that the mean of the paired differences d is > 0."""
    d = np.asarray(d, float)
    s = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float(((s * np.abs(d)).mean(1) >= d.mean() - 1e-12).mean())


def analyse(out):
    out, lines, dec = Path(out), [], {}
    a = pd.read_csv(out / "phase6_A.csv"); a["A"] = a["lambda1 active d4"] / a["lambda1 clean"]
    blocks = []
    for (ds, arch, seed), g in a.groupby(["dataset", "arch", "seed"]):
        ok = g.loc[g.model == "none (base)", "balanced acc"].iloc[0] >= MIN_BALANCED_ACC
        r = {"dataset": ds, "arch": arch, "seed": seed, "n": len(g), "learned": bool(ok)}
        for t in ("SGD-UAP fooling", "AS fooling", "UAP fooling"):
            for k in ("lambda1 clean", "lambda1 active d4", "lambda1 random d4", "trace clean"):
                r[f"{k} | {t}"] = rank_corr(g[k], g[t])
        adv = g.model.isin(ADVERSARIAL)
        r["median A adv"], r["median A non-adv"] = g.A[adv].median(), g.A[~adv].median()
        blocks.append(r)
    blocks = pd.DataFrame(blocks); blocks.to_csv(out / "phase6_blocks.csv", index=False)
    B = blocks[blocks.learned]; complete = len(blocks) == len(PART_A) and (blocks.n == 6).all()
    t = "SGD-UAP fooling"
    d1 = B[f"lambda1 active d4 | {t}"] - B[f"lambda1 clean | {t}"]
    d2 = B[f"lambda1 active d4 | {t}"] - B[f"lambda1 random d4 | {t}"]
    w3 = int((B["median A adv"] < B["median A non-adv"]).sum())
    for name, d in (("H1 shifted > clean", d1), ("H2 active shift > random shift", d2)):
        p = signflip_p(d); dec[name] = bool(d.mean() > 0 and p < 0.05)
        lines.append(f"{name}: mean within-block rho difference {d.mean():+.3f} over {len(d)} blocks, "
                     f"{int((d > 1e-9).sum())} up / {int((d < -1e-9).sum())} down, exact p = {p:.4f} -> {'MET' if dec[name] else 'NOT MET'}")
    dec["H3"] = w3 >= 0.8 * len(B)
    lines.append(f"H3 lower amplification after adversarial training: {w3}/{len(B)} blocks (need 80%) -> {'MET' if dec['H3'] else 'NOT MET'}")
    # Sensitivity (protocol amendment of 22 Dec 2026): without the block known to mix two base models.
    Bx = B[~((B.dataset == "octmnist") & (B.arch == "vgg19") & (B.seed == 2))]
    for name, k in (("H1", "lambda1 clean"), ("H2", "lambda1 random d4")):
        d = Bx[f"lambda1 active d4 | {t}"] - Bx[f"{k} | {t}"]
        lines.append(f"  {name} without OCTMNIST VGG-19 seed 2: {d.mean():+.3f} over {len(d)} blocks, exact p = {signflip_p(d):.4f}")
    lines.append(f"  H3 without it: {int((Bx['median A adv'] < Bx['median A non-adv']).sum())}/{len(Bx)} blocks")
    f = out / "phase6_B.csv"
    if f.exists():
        b, sel = pd.read_csv(f), []
        for (ds, arch, seed), g in b.groupby(["dataset", "arch", "seed"]):
            g = g.set_index("model"); base = g.loc["none (base)"]
            r = {"dataset": ds, "arch": arch, "learned": bool(base["balanced acc"] >= MIN_BALANCED_ACC)}
            for s in SHIFTS:    # largest admissible beta, chosen on validation accuracy only; else the base model
                adm = [x for x in BETAS if f"{s} beta={x}" in g.index and g.loc[f"{s} beta={x}", "val acc"] >= base["val acc"] - MAX_VAL_DROP]
                row = g.loc[f"{s} beta={max(adm)}"] if adm else base
                r[f"{s} beta"] = max(adm) if adm else 0.0
                for k in ("AS fooling", "SGD-UAP fooling", "transfer fooling", "clean acc"):
                    r[f"{s} | {k}"] = row[k]
                r[f"{s} | mean fooling"] = (row["AS fooling"] + row["SGD-UAP fooling"]) / 2
                r[f"{s} | A"] = row["lambda1 active d4"] / row["lambda1 clean"]
            sel.append(r)
        sel = pd.DataFrame(sel); sel.to_csv(out / "phase6_intervention.csv", index=False); S = sel[sel.learned]
        res = []
        for other in ("random", "none"):
            d = S[f"{other} | mean fooling"] - S["active | mean fooling"]; p = signflip_p(d); res.append(d.mean() > 0 and p < 0.05)
            lines.append(f"H4 active-shift penalty vs {other}: fooling lower by {100 * d.mean():+.1f} points over {len(d)} settings, exact p = {p:.4f}")
        dec["H4"] = bool(all(res)); lines.append(f"H4 -> {'MET' if dec['H4'] else 'NOT MET'}")
        complete = complete and len(sel) == len(PART_B) and len(b) == len(PART_B) * (1 + len(SHIFTS) * len(BETAS))
    else:
        complete = False
    lines.append("ALL MODELS PRESENT" if complete else "INCOMPLETE RUN: these are not the decisions")
    print("\n".join(lines)); (out / "phase6_decision.txt").write_text("\n".join(lines) + "\n")
    (out / "phase6_decision.json").write_text(json.dumps({"complete": bool(complete), **dec}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None,
                    help="folder for model weights (default OUT/models); a local disk keeps Google Drive from filling up")
    ap.add_argument("--bases", default=None, help="folder for base-model weights (default: the --models folder)")
    ap.add_argument("--analyse", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--part", choices=["A", "B", "both"], default="both"); z = ap.parse_args()
    if not z.analyse:
        R = Runner(z.out, z.smoke, z.models, z.bases)
        if z.part in ("A", "both"): R.run("A", PART_A, DEFENSES)
        if z.part in ("B", "both"): R.run("B", PART_B, [f"{s} beta={b}" for s in SHIFTS for b in BETAS])
    analyse(z.out)
