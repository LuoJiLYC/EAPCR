"""Variant heatmap comparison: full vs noperm vs softmax, L1 + L2, seed 0.

Row 0: Ground-truth gain G | L2 usage (full) | L2 (noperm) | L2 (softmax)
Row 1: Ground-truth marginal MI | L1 exposure (full) | L1 (noperm) | L1 (softmax)

Expectation:
  full L2   -> lights up the four corners (the far XOR pairs) = aligns with G
  noperm L2 -> corners weaker / partially lost (no permuted branch reaches them)
  softmax L2-> collapsed (attribution destroyed)
  L1 (all)  -> diffuse, does not isolate the pairs
"""
import numpy as np, torch, torch.nn as nn
import gen, model as M, attribution as ATTR
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = dict(N=60, K_int=8, K_add=8, K_spur=8, rho=0.05, beta_int=1.2,
           beta_add=0.6, n_train=20000, n_test=5000)
seed = 0
d = gen.generate(seed=seed, **CFG)
N = d["N"]; lay = d["layout"]
off, vocab = M.make_offsets(N)
Xtr = torch.tensor(M.to_tokens(d["X_train"], off)); ytr = torch.tensor(d["y_train"])
Xte = torch.tensor(M.to_tokens(d["X_test"], off)); yte = torch.tensor(d["y_test"])
dev = "cuda" if torch.cuda.is_available() else "cpu"

nsub = min(8000, len(d["X_train"]))
MI, G = gen.truth_matrices(d["X_train"][:nsub], d["y_train"][:nsub])


def train(net, epochs=10):
    opt = torch.optim.Adam(net.parameters(), 1e-3); lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train(); pm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            idx = pm[i:i + 256]; opt.zero_grad()
            loss = lf(net(Xtr[idx].to(dev)), ytr[idx].to(dev)); loss.backward(); opt.step()
    return net


phis = {}
for v in ["full", "noperm", "softmax"]:
    torch.manual_seed(1000 + seed)
    net = M.EAPCR(N, vocab, lay, emb_dim=16, hidden=128, variant=v).to(dev)
    train(net)
    L1 = ATTR.phi_L1(net, Xte, dev)
    L2 = ATTR.phi_L2(net, Xte, yte, dev)
    phis[v] = (L1, L2)
    print(f"{v}: L1 max {L1.max():.3f}  L2 max {L2.max():.4f}", flush=True)

variants = ["full", "noperm", "softmax"]

# ---- shared color scales for the things actually being compared -----------
# 3 L2 panels share ONE scale; 3 L1 panels share ONE scale (L1 is ~5x larger).
# G and MI are ground-truth references, each on its own scale (different units/mag).
vmaxL2 = max(float(phis[v][1].max()) for v in variants)
vmaxL1 = max(float(phis[v][0].max()) for v in variants)
print(f"vmaxL2 (shared by 3 L2) = {vmaxL2:.4f}   "
      f"vmaxL1 (shared by 3 L1) = {vmaxL1:.4f}", flush=True)

fig, ax = plt.subplots(2, 4, figsize=(19, 9))

# Row 0: gain G (own scale) + L2 usage for each variant (SHARED L2 scale)
im = ax[0, 0].imshow(G, cmap="viridis", vmin=0, vmax=float(G.max()))
ax[0, 0].set_title(f"Ground truth gain G  [0–{G.max():.3f}]")
plt.colorbar(im, ax=ax[0, 0], shrink=.75)
for k, v in enumerate(variants):
    im = ax[0, k + 1].imshow(phis[v][1], cmap="viridis", vmin=0, vmax=vmaxL2)
    ax[0, k + 1].set_title(f"L2 usage — {v}  [0–{vmaxL2:.3f}]")
    plt.colorbar(im, ax=ax[0, k + 1], shrink=.75)

# Row 1: marginal MI (own scale) + L1 exposure for each variant (SHARED L1 scale)
im = ax[1, 0].imshow(MI, cmap="viridis", vmin=0, vmax=float(MI.max()))
ax[1, 0].set_title(f"Ground truth marginal MI  [0–{MI.max():.3f}]")
plt.colorbar(im, ax=ax[1, 0], shrink=.75)
for k, v in enumerate(variants):
    im = ax[1, k + 1].imshow(phis[v][0], cmap="viridis", vmin=0, vmax=vmaxL1)
    ax[1, k + 1].set_title(f"L1 exposure — {v}  [0–{vmaxL1:.3f}]")
    plt.colorbar(im, ax=ax[1, k + 1], shrink=.75)

fig.suptitle("3 L2 panels share one scale; 3 L1 panels share one (larger) scale; "
             "G and MI are references on their own scales", fontsize=12)
plt.tight_layout()
plt.savefig("fig_heatmaps_variants.png", dpi=130)
print("saved fig_heatmaps_variants.png", flush=True)

# ---- companion view: each panel self-normalised (reveals spatial pattern) --
# On the shared L2 scale, noperm (max 0.019) and softmax (max 0) look near-black,
# which faithfully shows ABSOLUTE collapse. To also see each variant's SPATIAL
# pattern (its ranking), plot each L2 panel normalised to its own max.
fig2, ax2 = plt.subplots(1, 4, figsize=(19, 4.6))
im = ax2[0].imshow(G, cmap="viridis"); ax2[0].set_title("Ground truth gain G (self-norm)")
plt.colorbar(im, ax=ax2[0], shrink=.8)
for k, v in enumerate(variants):
    L2 = phis[v][1]
    im = ax2[k + 1].imshow(L2, cmap="viridis")   # auto self-normalised
    ax2[k + 1].set_title(f"L2 — {v} (self-norm, max={L2.max():.3f})")
    plt.colorbar(im, ax=ax2[k + 1], shrink=.8)
plt.tight_layout()
plt.savefig("fig_heatmaps_L2_selfnorm.png", dpi=130)
print("saved fig_heatmaps_L2_selfnorm.png", flush=True)

# ---- requested figure: G | MI | L2 full | L2 noperm | L2 softmax ----------
# 3 L2 panels share ONE scale (variant comparison); G and MI are references
# each on its own scale (their magnitudes differ from L2 and from each other).
fig3, ax3 = plt.subplots(1, 5, figsize=(23, 4.6))
im = ax3[0].imshow(G, cmap="viridis", vmin=0, vmax=float(G.max()))
ax3[0].set_title(f"Ground truth gain G\n[0–{G.max():.3f}]")
plt.colorbar(im, ax=ax3[0], shrink=.78)
im = ax3[1].imshow(MI, cmap="viridis", vmin=0, vmax=float(MI.max()))
ax3[1].set_title(f"Ground truth marginal MI\n[0–{MI.max():.3f}]")
plt.colorbar(im, ax=ax3[1], shrink=.78)
for k, v in enumerate(variants):
    im = ax3[k + 2].imshow(phis[v][1], cmap="viridis", vmin=0, vmax=vmaxL2)
    ax3[k + 2].set_title(f"L2 usage — {v}\n[shared 0–{vmaxL2:.3f}]")
    plt.colorbar(im, ax=ax3[k + 2], shrink=.78)
fig3.suptitle("G and MI on their own reference scales; the 3 L2 panels share one scale "
              "(so full / noperm / softmax are directly comparable)", fontsize=12)
plt.tight_layout()
plt.savefig("fig_G_MI_L2_variants.png", dpi=130)
print("saved fig_G_MI_L2_variants.png", flush=True)

# ---- same 5 panels, ALL self-normalised (each to its own max) -------------
# Reveals every panel's spatial pattern (incl. noperm, whose absolute L2 is tiny).
# Trade-off: colours are NOT comparable across panels.
fig4, ax4 = plt.subplots(1, 5, figsize=(23, 4.6))
panels = [("Ground truth gain G", G), ("Ground truth marginal MI", MI),
          ("L2 usage — full", phis["full"][1]),
          ("L2 usage — noperm", phis["noperm"][1]),
          ("L2 usage — softmax", phis["softmax"][1])]
for a, (t, m) in zip(ax4, panels):
    im = a.imshow(m, cmap="viridis")          # auto self-normalised
    a.set_title(f"{t}\n(self-norm, max={m.max():.3f})")
    plt.colorbar(im, ax=a, shrink=.78)
fig4.suptitle("Each panel self-normalised to its own max — shows spatial pattern, "
              "NOT comparable across panels", fontsize=12)
plt.tight_layout()
plt.savefig("fig_G_MI_L2_variants_selfnorm.png", dpi=130)
print("saved fig_G_MI_L2_variants_selfnorm.png", flush=True)
