"""Lemma-1 mechanism-verification experiment: train, attribute, evaluate.

For each seed and each EAPCR variant:
  1. generate synthetic data with known per-pair interaction ground truth
  2. train the classifier
  3. compute per-pair attribution (L1 exposure, L2 usage, L3 occlusion)
  4. score recovery of POSITIVE (G>0) pairs and discrimination vs TRAP pairs
Also score the two oracles (marginal MI, interaction gain G) for reference.

Outputs: results.json  + figures (fig_trap_discrimination.png, fig_heatmaps.png)
"""
import argparse, json, time, os
import numpy as np
import torch
import torch.nn as nn

import gen, model as M, attribution as A, metrics as MET

VARIANTS = ["full", "noperm", "softmax"]


def train_one(net, Xtr, ytr, Xte, yte, device, epochs, bs=256, lr=1e-3, log=False):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    n = len(Xtr)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx].to(device); yb = ytr[idx].to(device)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        if log and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    ep{ep:3d} loss {loss.item():.4f} testacc {acc(net,Xte,yte,device):.4f}",
                  flush=True)
    return net


@torch.no_grad()
def acc(net, X, y, device, bs=1024):
    net.eval(); c = 0
    for i in range(0, len(X), bs):
        p = net(X[i:i + bs].to(device)).argmax(1).cpu()
        c += (p == y[i:i + bs]).sum().item()
    return c / len(X)


def run_seed(seed, cfg, device, epochs, log=False):
    d = gen.generate(seed=seed, n_train=cfg["n_train"], n_test=cfg["n_test"],
                     N=cfg["N"], K_int=cfg["K_int"], K_add=cfg["K_add"],
                     K_spur=cfg["K_spur"], rho=cfg["rho"],
                     beta_int=cfg["beta_int"], beta_add=cfg["beta_add"])
    N = d["N"]; lay = d["layout"]
    off, vocab = M.make_offsets(N)
    Xtr = torch.tensor(M.to_tokens(d["X_train"], off))
    ytr = torch.tensor(d["y_train"])
    Xte = torch.tensor(M.to_tokens(d["X_test"], off))
    yte = torch.tensor(d["y_test"])

    # oracle attributions from a labelled subsample (plug-in MI / G)
    nsub = min(8000, len(d["X_train"]))
    MI, G = gen.truth_matrices(d["X_train"][:nsub], d["y_train"][:nsub])
    CMI = MI + G

    out = {"seed": seed, "variants": {}, "oracles": {}, "test_acc": {}}
    out["oracles"]["marginal_MI"] = MET.evaluate(MI, lay, N)
    out["oracles"]["conditional_MI"] = MET.evaluate(CMI, lay, N)
    out["oracles"]["gain_G"] = MET.evaluate(G, lay, N)

    cand = MET.candidate_pairs(lay, N, n_random=120, seed=seed)
    phis = {}
    for v in cfg["variants"]:
        torch.manual_seed(1000 + seed)
        net = M.EAPCR(N, vocab, lay, emb_dim=cfg["emb_dim"], hidden=cfg["hidden"],
                      variant=v).to(device)
        if log: print(f"  [{v}] training...", flush=True)
        train_one(net, Xtr, ytr, Xte, yte, device, epochs, log=log)
        ta = acc(net, Xte, yte, device); out["test_acc"][v] = ta

        L1 = A.phi_L1(net, Xte, device)
        L2 = A.phi_L2(net, Xte, yte, device)
        rv = {"L1": MET.evaluate(L1, lay, N), "L2": MET.evaluate(L2, lay, N)}
        if cfg["do_L3"]:
            L3 = A.phi_L3(net, Xte[:cfg["n_l3"]], yte[:cfg["n_l3"]], device, cand)
            rv["L3"] = MET.evaluate_dict(L3, lay)
        out["variants"][v] = rv
        if v == "full":
            phis = {"L1": L1, "L2": L2, "MI": MI, "G": G}
        if log:
            print(f"  [{v}] testacc {ta:.4f} | "
                  f"L1 trapAUROC {rv['L1']['trap_auroc']:.3f} "
                  f"L2 trapAUROC {rv['L2']['trap_auroc']:.3f} "
                  f"L2 AUPRC {rv['L2']['auprc']:.3f}", flush=True)
    return out, phis, lay


def aggregate(results):
    """Mean +/- 95% CI across seeds for each variant/level/metric + Wilcoxon."""
    agg = {"variants": {}, "oracles": {}}
    seeds = [r["seed"] for r in results]
    def ci(vals):
        v = np.array(vals, float)
        m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        return [float(m), float(h)]
    for v in results[0]["variants"]:
        agg["variants"][v] = {}
        for lvl in results[0]["variants"][v]:
            agg["variants"][v][lvl] = {}
            for mk in results[0]["variants"][v][lvl]:
                agg["variants"][v][lvl][mk] = ci([r["variants"][v][lvl][mk] for r in results])
    for o in results[0]["oracles"]:
        agg["oracles"][o] = {mk: ci([r["oracles"][o][mk] for r in results])
                             for mk in results[0]["oracles"][o]}
    agg["test_acc"] = {v: ci([r["test_acc"][v] for r in results])
                       for v in results[0]["test_acc"]}
    # Wilcoxon: full/L2 mean_pos > mean_trap across seeds
    pm = [r["variants"]["full"]["L2"]["mean_pos"] for r in results]
    tm = [r["variants"]["full"]["L2"]["mean_trap"] for r in results]
    agg["wilcoxon_full_L2_pos_gt_trap"] = MET.wilcoxon_pos_gt_trap(pm, tm)
    agg["seeds"] = seeds
    return agg


def make_figures(agg, phis, lay, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Fig 1: trap-discrimination AUROC bars (L1/L2 + oracles) ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = ["EAPCR\n(L1 expose)", "EAPCR\n(L2 use)", "Oracle\nmarginal MI", "Oracle\ngain G"]
    vals = [agg["variants"]["full"]["L1"]["trap_auroc"][0],
            agg["variants"]["full"]["L2"]["trap_auroc"][0],
            agg["oracles"]["marginal_MI"]["trap_auroc"][0],
            agg["oracles"]["gain_G"]["trap_auroc"][0]]
    errs = [agg["variants"]["full"]["L1"]["trap_auroc"][1],
            agg["variants"]["full"]["L2"]["trap_auroc"][1], 0, 0]
    colors = ["#d98c5f", "#c0392b", "#7f8c8d", "#27ae60"]
    ax[0].bar(labels, vals, yerr=errs, color=colors, capsize=4)
    ax[0].axhline(0.5, ls="--", c="k", lw=1)
    ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("trap-discrimination AUROC")
    ax[0].set_title("Positive (G>0) vs Trap (marginal) pairs")

    labels2 = ["EAPCR L1", "EAPCR L2", "Oracle MI", "Oracle G"]
    vals2 = [agg["variants"]["full"]["L1"]["auprc"][0],
             agg["variants"]["full"]["L2"]["auprc"][0],
             agg["oracles"]["marginal_MI"]["auprc"][0],
             agg["oracles"]["gain_G"]["auprc"][0]]
    errs2 = [agg["variants"]["full"]["L1"]["auprc"][1],
             agg["variants"]["full"]["L2"]["auprc"][1], 0, 0]
    ax[1].bar(labels2, vals2, yerr=errs2, color=colors, capsize=4)
    ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("AUPRC (positive vs all)")
    ax[1].set_title("Recovery of positive pairs")
    plt.tight_layout(); plt.savefig(f"{outdir}/fig_trap_discrimination.png", dpi=140)
    plt.close()

    # --- Fig 2: attribution vs ground-truth heatmaps ---
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    for a, (mat, ttl) in zip(ax, [(phis["G"], "Ground truth gain G"),
                                   (phis["MI"], "Ground truth marginal MI"),
                                   (phis["L2"], "EAPCR L2 (usage)"),
                                   (phis["L1"], "EAPCR L1 (exposure)")]):
        im = a.imshow(mat, cmap="viridis"); a.set_title(ttl); plt.colorbar(im, ax=a, shrink=.8)
    plt.tight_layout(); plt.savefig(f"{outdir}/fig_heatmaps.png", dpi=130); plt.close()
    print("figures written to", outdir, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_test", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no_l3", action="store_true")
    ap.add_argument("--variants", type=str, default="full,noperm,softmax")
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()

    cfg = dict(N=60, K_int=8, K_add=8, K_spur=8, rho=0.05,
               beta_int=1.2, beta_add=0.6,
               n_train=args.n_train, n_test=args.n_test,
               emb_dim=16, hidden=128,
               variants=args.variants.split(","),
               do_L3=not args.no_l3, n_l3=512,
               permutation_rule="generator_matrix_auto_transpose",
               permutation_indices=M.build_permutation(60).tolist())
    if args.quick:
        cfg.update(n_train=4000, n_test=1000); args.epochs = 8; args.seeds = 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print(f"device={device} seed_start={args.seed_start} seeds={args.seeds} epochs={args.epochs} "
          f"variants={cfg['variants']} n_train={cfg['n_train']}", flush=True)

    t0 = time.time(); results = []; phis_full = None; lay = None
    for s in range(args.seed_start, args.seed_start + args.seeds):
        print(f"[seed {s}] {time.time()-t0:.0f}s", flush=True)
        out, phis, lay = run_seed(s, cfg, device, args.epochs, log=True)
        results.append(out)
        if phis_full is None:
            phis_full = phis
    agg = aggregate(results)

    with open(f"{args.out}/results.json", "w") as f:
        json.dump({"config": {k: v for k, v in cfg.items()},
                   "per_seed": results, "aggregate": agg}, f, indent=2)
    make_figures(agg, phis_full, lay, args.out)

    print("\n===== SUMMARY (mean +/- 95% CI over seeds) =====", flush=True)
    print("test acc:", {v: f"{a[0]:.3f}" for v, a in agg["test_acc"].items()})
    for v in cfg["variants"]:
        for lvl in agg["variants"][v]:
            r = agg["variants"][v][lvl]
            print(f"  {v:8s} {lvl}: trapAUROC={r['trap_auroc'][0]:.3f}+-{r['trap_auroc'][1]:.3f} "
                  f"AUPRC={r['auprc'][0]:.3f} P@k={r['prec_at_k'][0]:.3f} "
                  f"D={r['D_ratio'][0]:.2f}" if 'prec_at_k' in r else
                  f"  {v:8s} {lvl}: trapAUROC={r['trap_auroc'][0]:.3f} AUPRC={r['auprc'][0]:.3f}")
    print("oracle marginal MI: trapAUROC=%.3f AUPRC=%.3f" %
          (agg["oracles"]["marginal_MI"]["trap_auroc"][0], agg["oracles"]["marginal_MI"]["auprc"][0]))
    print("oracle gain G:      trapAUROC=%.3f AUPRC=%.3f" %
          (agg["oracles"]["gain_G"]["trap_auroc"][0], agg["oracles"]["gain_G"]["auprc"][0]))
    print("Wilcoxon full/L2 pos>trap:", agg["wilcoxon_full_L2_pos_gt_trap"])
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
