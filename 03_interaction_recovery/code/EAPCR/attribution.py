"""Per-pair interaction attribution from a trained EAPCR model.

Three levels of evidence (manuscript-relevant):
  L1  exposure : Phi_ij = E_x |A_ij|                 (what tanh(EE^T) exposes)
  L2  usage    : Phi_ij = E_x |A_ij * d logit_c/dA_ij|  (input x gradient)
  L3  causal   : Phi_ij = E_x [ loss(A with (i,j) zeroed) - loss(A) ]  (occlusion)

L2 gradients flow through BOTH the original and permuted conv branches because
P = M A M^T is a function of A, so hooking A captures dual-branch usage.
The interaction surface and L1 scores are symmetric. L2 cell gradients through
ordered convolution paths need not be exactly symmetric, so evaluation uses the
upper-triangle entry for each unordered pair.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def phi_L1(model, X, device, bs=512):
    N = model.N; acc = torch.zeros(N, N, device=device); n = 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device)
        _, A, _ = model(xb, return_A=True)
        acc += A.abs().sum(0); n += len(xb)
    return (acc / n).cpu().numpy()


def phi_L2(model, X, y, device, bs=512):
    """Input x gradient on the interaction surface, true-class logit."""
    N = model.N; acc = np.zeros((N, N)); n = 0
    model.eval()
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device); yb = y[i:i + bs].to(device)
        E = model.embed(xb)
        A = model.interaction_surface(E)
        A.retain_grad()
        logits = model.head_from_A(A, E)
        sel = logits.gather(1, yb[:, None]).sum()
        model.zero_grad(set_to_none=True)
        sel.backward()
        contrib = (A * A.grad).abs().sum(0).detach().cpu().numpy()
        acc += contrib; n += len(xb)
    return acc / n


def phi_L3(model, X, y, device, pairs, bs=512):
    """Occlusion: increase in CE loss when zeroing A_ij (and A_ji).

    Restricted to a candidate `pairs` list for tractability. Returns dict
    {(i,j): delta_loss}."""
    model.eval()
    out = {p: 0.0 for p in pairs}; n = 0
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = X[s:s + bs].to(device); yb = y[s:s + bs].to(device)
            E = model.embed(xb)
            A = model.interaction_surface(E)
            base = F.cross_entropy(model.head_from_A(A, E), yb, reduction="sum").item()
            for (i, j) in pairs:
                Ao = A.clone()
                Ao[:, i, j] = 0.0; Ao[:, j, i] = 0.0
                occ = F.cross_entropy(model.head_from_A(Ao, E), yb, reduction="sum").item()
                out[(i, j)] += (occ - base)
            n += len(xb)
    return {p: out[p] / n for p in pairs}
