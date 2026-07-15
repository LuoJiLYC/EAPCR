"""EAPCR implementation (faithful to the manuscript) + ablation variants.

Pipeline (paper Section 4):
  symbolic input [N] -> shared embedding  E in R^{N x Es}
  bilinear interaction surface            A = tanh(E E^T)  in R^{N x N}
  deterministic permutation               P = M A M^T
  dual conv sampling                       Z_A = cnn(A), Z_P = cnn(P)
  interaction repr                         z_int = concat(Z_A, Z_P) -> proj
  global context branch                    z_glob = mlp(flatten(E))
  residual fusion                          z = W*z_int + (1-W)*z_glob, W=sigmoid(w)
  classifier head                          logits = lin(z)

The forward is split as embed -> interaction_surface -> head_from_A so that
occlusion attribution can override A entries and re-run only the head.

Variants:
  variant='full'    : tanh surface, dual branch (default)
  variant='noperm'  : drop the permuted branch (Z_P removed)
  variant='softmax' : row-wise softmax surface instead of tanh
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def give_num(num=1024, l=32, m=32):
    """Return the flattened index order after transposing an l-by-m grid."""
    a = np.array([x for x in range(num)])
    a = a.reshape((l, m))
    a = np.transpose(a, (1, 0))
    return a.reshape([-1, ])


def auto_generate_parameters(new_size):
    l = math.floor(math.sqrt(new_size))
    m = math.ceil(new_size / l)
    size = l * m
    return size, l, m


def generator_matrix_auto(new_size):
    """Build the original EAPCR permutation matrix using feature count only."""
    size, l, m = auto_generate_parameters(new_size)
    num_list = give_num(size, l, m)
    num_list = num_list[num_list < new_size]
    matrix = np.zeros((new_size, new_size))
    for i, num in enumerate(num_list):
        matrix[i][num] = 1
    return matrix, size, l, m


def build_permutation(N, layout=None):
    """Return indices equivalent to P = M A M^T.

    The layout argument remains only for call compatibility and is not read.
    The permutation depends exclusively on the number of input features.
    """
    matrix, _, _, _ = generator_matrix_auto(N)
    return matrix.argmax(axis=1).astype(np.int64)


class CNNSampler(nn.Module):
    """Small conv stack that samples the NxN interaction surface."""
    def __init__(self, pool=8, ch=(16, 32)):
        super().__init__()
        self.c1 = nn.Conv2d(1, ch[0], 3, padding=1)
        self.c2 = nn.Conv2d(ch[0], ch[1], 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(pool)
        self.out_dim = ch[1] * pool * pool

    def forward(self, A):                      # A: [B, N, N]
        x = A.unsqueeze(1)                     # [B,1,N,N]
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = self.pool(x)
        return x.flatten(1)                    # [B, out_dim]


class EAPCR(nn.Module):
    def __init__(self, N, vocab, layout, emb_dim=16, hidden=128,
                 n_classes=2, variant="full", cnn_channels=(16, 32), cnn_pool=8):
        super().__init__()
        self.N = N; self.variant = variant
        self.emb = nn.Embedding(vocab, emb_dim)
        perm = build_permutation(N, layout)
        self.register_buffer("perm", torch.tensor(perm))

        self.cnn_A = CNNSampler(pool=cnn_pool, ch=cnn_channels)
        self.cnn_P = CNNSampler(pool=cnn_pool, ch=cnn_channels) if variant != "noperm" else None
        int_in = self.cnn_A.out_dim * (1 if variant == "noperm" else 2)
        self.int_proj = nn.Sequential(nn.Linear(int_in, hidden), nn.ReLU())
        self.glob = nn.Sequential(nn.Linear(N * emb_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.w = nn.Parameter(torch.zeros(1))          # fusion gate logit
        self.head = nn.Linear(hidden, n_classes)

    # ---- split forward ----------------------------------------------------
    def embed(self, x):                                # x: [B,N] token ids
        return self.emb(x)                             # [B,N,Es]

    def interaction_surface(self, E):
        A = torch.bmm(E, E.transpose(1, 2))            # [B,N,N]
        if self.variant == "softmax":
            return F.softmax(A, dim=-1)
        return torch.tanh(A)

    def head_from_A(self, A, E):
        z_A = self.cnn_A(A)
        if self.cnn_P is not None:
            P = A[:, self.perm][:, :, self.perm]       # M A M^T
            z_P = self.cnn_P(P)
            z_int = self.int_proj(torch.cat([z_A, z_P], dim=1))
        else:
            z_int = self.int_proj(z_A)
        z_glob = self.glob(E.flatten(1))
        W = torch.sigmoid(self.w)
        z = W * z_int + (1 - W) * z_glob
        return self.head(z)

    def forward(self, x, return_A=False):
        E = self.embed(x)
        A = self.interaction_surface(E)
        logits = self.head_from_A(A, E)
        if return_A:
            return logits, A, E
        return logits


# ---- token offsets: give every (column, value) a unique embedding id -------
def make_offsets(N, card=2):
    """All features binary by default -> vocab = N*card, col c value v -> c*card+v."""
    offsets = np.arange(N) * card
    return offsets, N * card


def to_tokens(X, offsets):
    return X + offsets[None, :]


if __name__ == "__main__":
    import gen
    d = gen.generate(seed=0, n_train=256, n_test=64)
    N = d["N"]; off, vocab = make_offsets(N)
    Xt = torch.tensor(to_tokens(d["X_train"], off))
    m = EAPCR(N, vocab, d["layout"])
    logits, A, E = m(Xt, return_A=True)
    print("logits", logits.shape, "A", A.shape, "sym err",
          (A - A.transpose(1, 2)).abs().max().item())
    print("perm[:16]", m.perm[:16].tolist())
    for v in ("full", "noperm", "softmax"):
        mm = EAPCR(N, vocab, d["layout"], variant=v)
        print(v, "ok", mm(Xt).shape)
