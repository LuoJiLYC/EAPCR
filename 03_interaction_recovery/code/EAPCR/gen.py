"""Synthetic ground-truth generator for the Lemma-1 mechanism-verification experiment.

We construct tabular data with a KNOWN per-pair interaction structure so we can
test whether EAPCR's learned interaction attribution corresponds to
*label-conditional* dependence (interaction gain G > 0) rather than mere
*marginal* co-variation.

Feature column layout (default N = 60), all features binary {0,1}:

  positive XOR pairs (G>0, marginally independent):
      a_k at col k           (k = 0..K_int-1)
      b_k at col (N-1-k)     -> far apart in default order; pair (k, N-1-k)
      label uses parity p_k = a_k XOR b_k
        -> I(Y;a_k)=I(Y;b_k)=0 individually, I(a_k;b_k)=0 marginally,
           but I(a_k;b_k|Y)>0  => POSITIVE interaction gain.

  additive main effects (G=0, individually informative):
      m_k at cols [K_int .. K_int+K_add-1]

  marginal "trap" pairs (high I(xi;xj) but G=0, label-irrelevant):
      s_k,t_k placed ADJACENT at cols [off .. off+2*K_spur-1]
        s_k = c_k,  t_k = c_k XOR Bernoulli(rho),  c_k independent of Y
        -> strong marginal dependence, ZERO interaction gain.

  noise: remaining columns, independent uniform, irrelevant.

The positive pairs are deliberately placed far apart while the trap pairs are
adjacent. This layout probes whether the model and its attribution recover
label-relevant interactions without using pair identities to construct the
permutation.
"""
import numpy as np

# ---- default configuration -------------------------------------------------
DEFAULTS = dict(
    N=60, K_int=8, K_add=8, K_spur=8,
    rho=0.05,            # trap flip prob (smaller -> stronger marginal corr)
    beta_int=1.2,        # per-pair parity weight in the label logit
    beta_add=0.6,        # per-main-effect weight in the label logit
    n_train=20000, n_test=5000,
)


def column_layout(N, K_int, K_add, K_spur):
    """Return role assignment + ground-truth pair sets (i<j tuples)."""
    pos_pairs = [(k, N - 1 - k) for k in range(K_int)]          # far apart
    off = K_int + K_add
    trap_pairs = [(off + 2 * k, off + 2 * k + 1) for k in range(K_spur)]  # adjacent
    a_cols = [k for k in range(K_int)]
    b_cols = [N - 1 - k for k in range(K_int)]
    m_cols = list(range(K_int, K_int + K_add))
    s_cols = [off + 2 * k for k in range(K_spur)]
    t_cols = [off + 2 * k + 1 for k in range(K_spur)]
    used = set(a_cols + b_cols + m_cols + s_cols + t_cols)
    noise_cols = [c for c in range(N) if c not in used]
    return dict(pos_pairs=pos_pairs, trap_pairs=trap_pairs,
                a_cols=a_cols, b_cols=b_cols, m_cols=m_cols,
                s_cols=s_cols, t_cols=t_cols, noise_cols=noise_cols)


def generate(seed=0, **cfg):
    c = dict(DEFAULTS); c.update(cfg)
    N, K_int, K_add, K_spur = c["N"], c["K_int"], c["K_add"], c["K_spur"]
    rho, b_int, b_add = c["rho"], c["beta_int"], c["beta_add"]
    n = c["n_train"] + c["n_test"]
    rng = np.random.default_rng(seed)
    lay = column_layout(N, K_int, K_add, K_spur)

    X = np.zeros((n, N), dtype=np.int64)

    # positive XOR pairs
    parity = np.zeros((n, K_int), dtype=np.int64)
    for k, (i, j) in enumerate(lay["pos_pairs"]):
        a = rng.integers(0, 2, n); b = rng.integers(0, 2, n)
        X[:, i] = a; X[:, j] = b
        parity[:, k] = a ^ b

    # additive main effects
    main = np.zeros((n, K_add), dtype=np.int64)
    for idx, col in enumerate(lay["m_cols"]):
        m = rng.integers(0, 2, n)
        X[:, col] = m; main[:, idx] = m

    # marginal trap pairs (label-irrelevant, strongly correlated)
    for (i, j) in lay["trap_pairs"]:
        cc = rng.integers(0, 2, n)
        flip = (rng.random(n) < rho).astype(np.int64)
        X[:, i] = cc
        X[:, j] = cc ^ flip

    # noise
    for col in lay["noise_cols"]:
        X[:, col] = rng.integers(0, 2, n)

    # label: additive in parity bits and main effects (signed +/-1)
    logit = (b_int * (2 * parity - 1).sum(1) + b_add * (2 * main - 1).sum(1))
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p).astype(np.int64)

    ntr = c["n_train"]
    data = dict(
        X_train=X[:ntr], y_train=y[:ntr],
        X_test=X[ntr:], y_test=y[ntr:],
        layout=lay, cfg=c, N=N,
    )
    return data


# ---- plug-in mutual-information ground-truth (discrete features) ------------
def _entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return -(p * np.log(p)).sum()


def mi_pair(xi, xj):
    """I(xi; xj) via plug-in joint histogram (nats)."""
    K = int(max(xi.max(), xj.max())) + 1
    joint = np.zeros((K, K))
    np.add.at(joint, (xi, xj), 1)
    Hi = _entropy(joint.sum(1)); Hj = _entropy(joint.sum(0)); Hij = _entropy(joint)
    return max(Hi + Hj - Hij, 0.0)


def cmi_pair(xi, xj, y):
    """I(xi; xj | Y) = sum_y P(y) I(xi;xj | Y=y)."""
    total = 0.0; n = len(y)
    for v in np.unique(y):
        m = y == v
        total += m.mean() * mi_pair(xi[m], xj[m])
    return total


def gain_pair(xi, xj, y):
    """Interaction gain G = I(xi;xj|Y) - I(xi;xj)."""
    return cmi_pair(xi, xj, y) - mi_pair(xi, xj)


def truth_matrices(X, y):
    """Return symmetric NxN matrices of marginal MI and interaction gain G."""
    N = X.shape[1]
    MI = np.zeros((N, N)); G = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            mi = mi_pair(X[:, i], X[:, j])
            g = cmi_pair(X[:, i], X[:, j], y) - mi
            MI[i, j] = MI[j, i] = mi
            G[i, j] = G[j, i] = g
    return MI, G


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    d = generate(seed=seed, n_train=4000, n_test=1000)
    lay = d["layout"]
    print("class balance (train):", d["y_train"].mean().round(3))
    # use a subsample for the (slow) plug-in truth check
    Xs, ys = d["X_train"][:4000], d["y_train"][:4000]
    print("\n== ground-truth verification (plug-in MI / G, nats) ==")
    print("positive pairs (expect MI~0, G>0):")
    for (i, j) in lay["pos_pairs"]:
        print(f"  ({i:2d},{j:2d})  MI={mi_pair(Xs[:,i],Xs[:,j]):.4f}  "
              f"G={gain_pair(Xs[:,i],Xs[:,j],ys):+.4f}")
    print("trap pairs (expect MI>>0, G~0):")
    for (i, j) in lay["trap_pairs"]:
        print(f"  ({i:2d},{j:2d})  MI={mi_pair(Xs[:,i],Xs[:,j]):.4f}  "
              f"G={gain_pair(Xs[:,i],Xs[:,j],ys):+.4f}")
    # a few random noise pairs
    rng = np.random.default_rng(1)
    nc = lay["noise_cols"]
    print("noise pairs (expect MI~0, G~0):")
    for _ in range(4):
        i, j = sorted(rng.choice(nc, 2, replace=False))
        print(f"  ({i:2d},{j:2d})  MI={mi_pair(Xs[:,i],Xs[:,j]):.4f}  "
              f"G={gain_pair(Xs[:,i],Xs[:,j],ys):+.4f}")
