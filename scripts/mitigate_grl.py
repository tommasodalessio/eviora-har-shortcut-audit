"""Mitigation: train an IMU activity classifier with an adversary that must NOT recognise the cohort
on the bridge class (`lay`), via a gradient reversal layer (Ganin & Lempitsky 2015).

Why only on `lay`: in EVIORA-HAR fall == young cohort, so removing all cohort information would also
remove the fall. `lay` is the only class both cohorts perform, so there the representation should not
tell young from older. The adversary sees only `lay` windows.

Model: compact 1D CNN on 60-sample windows (1 s, stride 30, as the authors' Table 9 inputs), 30 channels,
standardised with the training-fold statistics. 11-class fine-grained task (as in the paper).
    encoder (3 conv blocks -> 64-d embedding) -> classifier (11 classes)
                                              -> GRL(lambda) -> adversary (young vs older), lay windows only
lambda ramps from 0 to its final value with the usual schedule 2/(1+exp(-10p)) - 1.

Evaluation, subject-level 5-fold CV (splits/subject_5fold_seed0.csv), for each lambda and seed:
  task   window accuracy / macro-F1 (11 classes), segment-level fall-vs-non-fall AUC
  P1-emb can the cohort still be read from the model's embedding of held-out `lay` segments?
         Linear probe (logistic regression) with an INNER subject-level CV among the held-out fold's
         subjects, so the probe never sees a subject the encoder was trained on.
  P2-emb same on the embedding of the first second of untrimmed recordings (falls vs walk/stand-to-sit),
         plus the AUC of the model's own fall probability on that second.
Out-of-fold probe predictions go to results/probes/oof/mitigation.csv.gz, read by stats_report.py
(CIs, and paired before/after comparisons against lambda = 0).

    cd ~/eviora-har/eviora-shortcuts
    PYTHONPATH=src nohup python3 -u scripts/mitigate_grl.py > results/mitigation.log 2>&1 &
    options: --lambdas 0 0.1 0.3 1 --seeds 0 1 2 --epochs 30 --quick (1 seed, 2 lambdas, 5 epochs)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eviora.eval.splits import attach
from eviora.io import load_imu, load_metadata
from eviora.probes.cv import OOF

WIN, STRIDE = 60, 30
OUT = Path("results/mitigation")

ap = argparse.ArgumentParser()
ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, lambdas 0 and 1, 5 epochs")
ap.add_argument("--no-p2", action="store_true", help="skip the untrimmed pre-onset evaluation")
args = ap.parse_args()
if args.quick:
    args.lambdas, args.seeds, args.epochs = [0.0, 1.0], [0], 5
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, flush=True)
folds_tab = pd.read_csv("splits/subject_5fold_seed0.csv")

# ------------------------------------------------------------------ data
meta = load_metadata("trimmed")
meta = meta[meta["IMU"]].reset_index(drop=True)
meta["fold"] = attach(meta, folds_tab).to_numpy()
CLASSES = sorted(meta["label"].unique())
cls_id = {c: i for i, c in enumerate(CLASSES)}

cache = OUT / "windows.npz"
if cache.exists():
    z = np.load(cache)
    X, seg = z["X"], z["seg"]
else:
    print("windowing", len(meta), "segments ...", flush=True)
    Xs, segs = [], []
    for i, r in meta.iterrows():
        x = load_imu(r)
        if not np.isfinite(x).all():
            continue
        for s in range(0, len(x) - WIN + 1, STRIDE):
            Xs.append(x[s:s + WIN])
            segs.append(i)
    X, seg = np.stack(Xs).astype(np.float32), np.asarray(segs)
    np.savez(cache, X=X, seg=seg)
y_cls = meta["label"].map(cls_id).to_numpy()[seg]
y_young = meta["young"].to_numpy().astype(int)[seg]
is_lay = (meta["label"] == "lay").to_numpy()[seg]
w_fold = meta["fold"].to_numpy()[seg]
print(f"windows: {len(X)} from {len(np.unique(seg))} segments | lay windows {int(is_lay.sum())}", flush=True)

# untrimmed first second (P2)
P2 = None
if not args.no_p2:
    try:
        um = load_metadata("untrimmed")
        um = um[um["IMU"] & um["source_activity_id"].isin(["A01", "A02", "A06", "A07", "A08"])].reset_index(drop=True)
        um["fold"] = attach(um, folds_tab).to_numpy()
        c2 = OUT / "p2_first_second.npz"
        if c2.exists():
            z = np.load(c2)
            X2, keep2 = z["X"], z["keep"]
        else:
            X2, keep2 = [], []
            for _, r in um.iterrows():
                x = load_imu(r)
                ok = len(x) >= 2 * WIN and np.isfinite(x[:WIN]).all()
                X2.append(x[:WIN] if ok else np.zeros((WIN, 30), np.float32))
                keep2.append(ok)
            X2, keep2 = np.stack(X2).astype(np.float32), np.asarray(keep2)
            np.savez(c2, X=X2, keep=keep2)
        P2 = (um[keep2].reset_index(drop=True), X2[keep2])
        print(f"P2 recordings: {len(P2[0])} (falls {int(P2[0]['is_fall'].sum())})", flush=True)
    except Exception as e:
        print("P2 evaluation skipped:", type(e).__name__, e, flush=True)


# ------------------------------------------------------------------ model
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    def __init__(self, n_cls, ch=30, emb=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, emb, 3, padding=1), nn.BatchNorm1d(emb), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(emb, n_cls))
        self.adv = nn.Sequential(nn.Linear(emb, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, lam=0.0):
        e = self.enc(x.transpose(1, 2))
        return self.cls(e), self.adv(GradReverse.apply(e, lam)).squeeze(1), e


def batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n, bs)]


def train(Xtr, ytr, youngtr, laytr, lam_final, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(len(CLASSES)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    cw = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(cw.sum() / np.maximum(cw, 1) / len(CLASSES), dtype=torch.float32,
                                                 device=dev))
    pos = youngtr[laytr].mean() if laytr.any() else 0.5
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=dev))
    Xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(ytr, device=dev)
    yo, la = torch.tensor(youngtr, dtype=torch.float32, device=dev), torch.tensor(laytr, device=dev)
    steps = args.epochs * int(np.ceil(len(Xtr) / args.batch))
    step = 0
    for ep in range(args.epochs):
        net.train()
        tot = adv_acc = n_lay = 0.0
        for b in batches(len(Xtr), args.batch, rng):
            p = step / steps
            lam = lam_final * (2 / (1 + np.exp(-10 * p)) - 1)
            logits, adv, _ = net(Xt[b], lam)
            loss = ce(logits, yt[b])
            m = la[b]
            if m.any():
                loss = loss + bce(adv[m], yo[b][m])  # GRL makes the encoder maximise this
                adv_acc += ((adv[m] > 0).float() == yo[b][m]).float().sum().item()
                n_lay += m.sum().item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            step += 1
    return net, adv_acc / max(n_lay, 1)


@torch.no_grad()
def embed(net, X):
    net.eval()
    outs = [net(torch.tensor(X[i:i + 4096], device=dev)) for i in range(0, len(X), 4096)]
    logits = torch.cat([o[0] for o in outs]).softmax(1).cpu().numpy()
    emb = torch.cat([o[2] for o in outs]).cpu().numpy()
    return logits, emb


def inner_probe(E, y, subj, seed):
    """Linear probe with a subject-level inner CV among held-out subjects -> out-of-fold scores (NaN if too few)."""
    p = np.full(len(y), np.nan)
    n_splits = min(5, pd.Series(y, index=subj).groupby(level=0).first().value_counts().min())
    if n_splits < 2:
        return p
    for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(E, y, subj):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1))
        p[te] = m.fit(E[tr], y[tr]).predict_proba(E[te])[:, 1]
    return p


# ------------------------------------------------------------------ run
oof = OOF("mitigation")
rows = []
fall_cls = [cls_id[c] for c in CLASSES if c.startswith("fall")]
seg_young = meta["young"].to_numpy().astype(int)
for lam in args.lambdas:
    for seed in args.seeds:
        t0 = time.time()
        lay_parts, p2_parts = [], []
        for f in sorted(np.unique(w_fold)):
            tr, te = w_fold != f, w_fold == f
            mu, sd = X[tr].reshape(-1, 30).mean(0), X[tr].reshape(-1, 30).std(0) + 1e-6
            norm = lambda a: ((a - mu) / sd).astype(np.float32)
            net, adv_acc = train(norm(X[tr]), y_cls[tr], y_young[tr], is_lay[tr], lam, seed * 100 + f)
            prob, emb = embed(net, norm(X[te]))
            pred = prob.argmax(1)
            # segment level: mean of window probabilities / embeddings
            d = pd.DataFrame(prob, columns=CLASSES).assign(seg=seg[te])
            sp = d.groupby("seg").mean()
            seg_ids = sp.index.to_numpy()
            seg_fall = meta.loc[seg_ids, "is_fall"].to_numpy().astype(int)
            fall_score = sp[[CLASSES[i] for i in fall_cls]].sum(axis=1).to_numpy()
            se = pd.DataFrame(emb).assign(seg=seg[te]).groupby("seg").mean()
            lay_seg = se.index[(meta.loc[se.index, "label"] == "lay").to_numpy()]
            lay_parts.append((lay_seg.to_numpy(), se.loc[lay_seg].to_numpy()))
            r = {"lambda": lam, "seed": seed, "fold": int(f), "adv_train_acc_lay": adv_acc,
                 "win_acc": accuracy_score(y_cls[te], pred), "win_macro_f1": f1_score(y_cls[te], pred, average="macro"),
                 "seg_acc": accuracy_score(meta.loc[seg_ids, "label"].map(cls_id), sp.to_numpy().argmax(1)),
                 "seg_fall_auc": roc_auc_score(seg_fall, fall_score)}
            if P2 is not None:
                um, X2 = P2
                m2 = (um["fold"] == f).to_numpy()
                if m2.any():
                    prob2, emb2 = embed(net, norm(X2[m2]))
                    p2_parts.append((np.flatnonzero(m2), emb2, prob2[:, fall_cls].sum(1)))
            rows.append(r)
        # P1 on the embedding, inner CV per outer fold, pooled out-of-fold scores
        lay_idx = np.concatenate([a for a, _ in lay_parts])
        p1 = np.concatenate([inner_probe(E, seg_young[a], meta.loc[a, "subject_id"].to_numpy(), seed)
                             for a, E in lay_parts])
        ok = np.isfinite(p1)
        oof.add(f"P1_emb_lay_lambda{lam:g}", "logreg", lay_idx[ok], meta.loc[lay_idx[ok], "subject_id"],
                seg_young[lay_idx[ok]], p1[ok], seed=seed)
        summ = {"lambda": lam, "seed": seed, "P1_emb_auc": roc_auc_score(seg_young[lay_idx[ok]], p1[ok])}
        if p2_parts:
            um = P2[0]
            idx2 = np.concatenate([a for a, _, _ in p2_parts])
            y2 = um.loc[idx2, "is_fall"].to_numpy().astype(int)
            p2 = np.concatenate([inner_probe(E, um.loc[a, "is_fall"].to_numpy().astype(int),
                                             um.loc[a, "subject_id"].to_numpy(), seed) for a, E, _ in p2_parts])
            own = np.concatenate([s for _, _, s in p2_parts])
            ok2 = np.isfinite(p2)
            oof.add(f"P2_emb_first_second_lambda{lam:g}", "logreg", idx2[ok2], um.loc[idx2[ok2], "subject_id"],
                    y2[ok2], p2[ok2], seed=seed)
            oof.add(f"P2_model_fall_score_first_second_lambda{lam:g}", "cnn", idx2, um.loc[idx2, "subject_id"],
                    y2, own, seed=seed)
            summ.update(P2_emb_auc=roc_auc_score(y2[ok2], p2[ok2]), P2_model_score_auc=roc_auc_score(y2, own))
        fr = pd.DataFrame([r for r in rows if r["lambda"] == lam and r["seed"] == seed])
        summ.update({k: fr[k].mean() for k in ("win_acc", "win_macro_f1", "seg_acc", "seg_fall_auc", "adv_train_acc_lay")})
        print(f"lambda {lam:g} seed {seed} ({time.time() - t0:.0f}s): " +
              " | ".join(f"{k} {v:.3f}" for k, v in summ.items() if k not in ("lambda", "seed")), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "folds.csv", index=False)

folds = pd.DataFrame(rows)
folds.to_csv(OUT / "folds.csv", index=False)
oof.save()
print("\n", folds.groupby("lambda")[["win_acc", "win_macro_f1", "seg_acc", "seg_fall_auc", "adv_train_acc_lay"]]
      .agg(["mean", "std"]).round(4).to_string())
print("\nnext: PYTHONPATH=src python3 scripts/stats_report.py   (adds the mitigation tables)")
