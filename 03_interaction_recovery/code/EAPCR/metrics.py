"""Evaluation of per-pair attribution against the injected ground truth.

Frames recovery as ranking the positive (G>0) pairs above all others, with a
special focus on discriminating positive pairs from the marginal "trap" pairs.

Key reported numbers:
  auprc          : AUPRC for positive pairs vs all other upper-tri pairs
  auroc          : AUROC, same setup
  prec_at_k      : precision@k, k = #positive pairs
  trap_auroc     : *** AUROC restricted to positive vs trap pairs ***
                   ~1.0 => label-conditional ; ~0.5 => purely marginal
  D_ratio        : mean Phi(positive) / mean Phi(trap)
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon


def _upper_pairs(N):
    return [(i, j) for i in range(N) for j in range(i + 1, N)]


def score_vector(Phi, pairs):
    return np.array([Phi[i, j] for (i, j) in pairs])


def evaluate(Phi, layout, N):
    pos = set(layout["pos_pairs"]); trap = set(layout["trap_pairs"])
    allp = _upper_pairs(N)
    s = score_vector(Phi, allp)
    lbl = np.array([1 if p in pos else 0 for p in allp])

    res = {}
    res["auprc"] = float(average_precision_score(lbl, s))
    res["auroc"] = float(roc_auc_score(lbl, s))
    k = len(pos)
    topk = set(tuple(allp[idx]) for idx in np.argsort(-s)[:k])
    res["prec_at_k"] = len(topk & pos) / k

    pos_s = np.array([Phi[i, j] for (i, j) in pos])
    trap_s = np.array([Phi[i, j] for (i, j) in trap])
    # trap discrimination: positive (1) vs trap (0) only
    yy = np.r_[np.ones(len(pos_s)), np.zeros(len(trap_s))]
    ss = np.r_[pos_s, trap_s]
    res["trap_auroc"] = float(roc_auc_score(yy, ss))
    res["D_ratio"] = float(pos_s.mean() / (abs(trap_s.mean()) + 1e-12))
    res["mean_pos"] = float(pos_s.mean())
    res["mean_trap"] = float(trap_s.mean())
    # noise floor
    noise_pairs = [(i, j) for (i, j) in allp
                   if i in layout["noise_cols"] and j in layout["noise_cols"]]
    res["mean_noise"] = float(np.mean([Phi[i, j] for (i, j) in noise_pairs]))
    return res


def candidate_pairs(layout, N, n_random=120, seed=0):
    """positive + trap + random sample, for L3 occlusion / compact ranking."""
    rng = np.random.default_rng(seed)
    cand = list(layout["pos_pairs"]) + list(layout["trap_pairs"])
    allp = _upper_pairs(N); s = set(cand)
    pool = [p for p in allp if p not in s]
    idx = rng.choice(len(pool), min(n_random, len(pool)), replace=False)
    cand += [pool[i] for i in idx]
    return cand


def evaluate_dict(phi_dict, layout):
    """Same metrics for a dict-based score (e.g. L3 occlusion over candidates)."""
    pos = list(layout["pos_pairs"]); trap = list(layout["trap_pairs"])
    pairs = list(phi_dict.keys()); s = np.array([phi_dict[p] for p in pairs])
    lbl = np.array([1 if p in set(pos) else 0 for p in pairs])
    res = {}
    res["auprc"] = float(average_precision_score(lbl, s)) if lbl.sum() else float("nan")
    res["auroc"] = float(roc_auc_score(lbl, s)) if 0 < lbl.sum() < len(lbl) else float("nan")
    pos_s = np.array([phi_dict[p] for p in pos]); trap_s = np.array([phi_dict[p] for p in trap])
    yy = np.r_[np.ones(len(pos_s)), np.zeros(len(trap_s))]; ss = np.r_[pos_s, trap_s]
    res["trap_auroc"] = float(roc_auc_score(yy, ss))
    res["mean_pos"] = float(pos_s.mean()); res["mean_trap"] = float(trap_s.mean())
    res["D_ratio"] = float(pos_s.mean() / (abs(trap_s.mean()) + 1e-12))
    return res


def wilcoxon_pos_gt_trap(pos_means, trap_means):
    """Across seeds: test Phi(pos) > Phi(trap)."""
    pos_means = np.asarray(pos_means); trap_means = np.asarray(trap_means)
    if len(pos_means) < 5:
        return dict(stat=float("nan"), p=float("nan"))
    st, p = wilcoxon(pos_means, trap_means, alternative="greater")
    return dict(stat=float(st), p=float(p))
