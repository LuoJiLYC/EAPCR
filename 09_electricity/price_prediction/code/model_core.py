"""
Task 6 - Global EAPCR with temperature(/precip) lag features, linear embedding.

Per-hour samples (de-duplicated from week-pair npz):
  target  : load at hour t  (standardised)
  features:
    calendar (hour,dow,month,holiday) of hour t  -> one offset Embedding table
    load at t-168 (last-week same hour)           -> Linear(1,d)
    temp at t, t-1..t-N (shared)                  -> shared Linear(1,d)
    precip at t (+ t-1..t-N if --precip-lag)       -> shared Linear(1,d)

Usage:
  python task6_eapcr_lag.py --N 24
  python task6_eapcr_lag.py --N 24 --precip-lag
"""
import argparse, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

EXPORT_ROOT = Path(__file__).resolve().parents[1]
DATA = EXPORT_ROOT / 'data'
OUT  = EXPORT_ROOT / 'results' / 'raw'
STD_MW, MEAN_MW = 1546.2769056174552, 7020.448952905483
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---- column map in X:(N,168,13) ----
# 0 load_p | 1 temp_p 2 precip_p | 3 temp_f 4 precip_f
# 5 hour_p 6 dow_p 7 month_p 8 hol_p | 9 hour_f 10 dow_f 11 month_f 12 hol_f

def reconstruct(split):
    d = np.load(DATA / f'{split}.npz')
    X, y = d['X'], d['y']
    def stitch(w1col, w2col):
        head = np.concatenate([X[0, :, w1col], X[0, :, w2col]])   # 336
        tail = X[1:, -1, w2col]                                    # N-1
        return np.concatenate([head, tail])
    load = np.concatenate([np.concatenate([X[0, :, 0], y[0]]), y[1:, -1]])
    temp   = stitch(1, 3)
    precip = stitch(2, 4)
    hour   = stitch(5, 9).astype(np.int64)
    dow    = stitch(6, 10).astype(np.int64)
    month  = stitch(7, 11).astype(np.int64)
    hol    = stitch(8, 12).astype(np.int64)
    return dict(load=load, temp=temp, precip=precip,
                hour=hour, dow=dow, month=month, hol=hol)

T_HEAT, T_COOL = 15.0, 18.0   # data-driven balance band (train load-vs-temp U bottom)

def hol_dist(hol, cap=48):
    L = len(hol); dn = np.empty(L, np.float32); dp = np.empty(L, np.float32)
    d = cap
    for i in range(L - 1, -1, -1):
        d = 0 if hol[i] == 1 else min(cap, d + 1); dn[i] = d
    d = cap
    for i in range(L):
        d = 0 if hol[i] == 1 else min(cap, d + 1); dp[i] = d
    return dn / cap, dp / cap

def build(series, N, precip_lag, st, hdd=False, histload=False, histtemp=False, histfuture=False, holctx=False, use_holdist=False, no336=False, holwin48=False, holcount=False, holwin72=False, christmas=False, tempday=False):
    load, temp, precip = series['load'], series['temp'], series['precip']
    L = len(load)
    t0 = max(168, N)
    if histload: t0 = max(t0, 169 if no336 else 336)
    if histtemp: t0 = max(t0, 336)
    fut = max(6 if histfuture else 0, 24 if holctx else 0, 48 if (holwin48 or tempday) else 0, 72 if (holcount or holwin72) else 0)
    idx = np.arange(t0, L - fut)
    cat_cols = [series['hour'][idx], series['dow'][idx], series['month'][idx], series['hol'][idx]]
    if holctx:
        cat_cols += [series['hol'][idx - 24], series['hol'][idx + 24]]
    if holwin48:
        cat_cols += [series['hol'][idx - 48], series['hol'][idx + 48]]
    if holwin72:
        cat_cols += [series['hol'][idx - 72], series['hol'][idx + 72]]
    cat = np.stack(cat_cols, axis=1)   # (M,4 or 6)
    if histload and no336:
        load_wk = np.stack([load[idx - 168], load[idx - 169], load[idx - 167]], axis=1).astype(np.float32)  # (M,3)
    elif histload:
        load_wk = np.stack([load[idx - 168], load[idx - 336],
                            load[idx - 169], load[idx - 167]], axis=1).astype(np.float32)  # (M,4)
    else:
        load_wk = load[idx - 168][:, None].astype(np.float32)             # (M,1)
    tz = (temp - st['tm']) / st['ts']
    pz = (precip - st['pm']) / st['ps']
    offs = list(range(N + 1))                       # temp_now + recent lags
    if histtemp:
        offs += [168, 336, 169, 167]                # last-week / 2-week anchor temps
    if histfuture:
        offs += [-1, -2, -3, -4, -5, -6]            # future temps i+1..i+6
    if tempday:
        offs += [24, -24, 48, -48]                   # day-aligned temp context
    if hdd:
        hz = (np.maximum(0, T_HEAT - temp) - st['hm']) / st['hs']
        cz = (np.maximum(0, temp - T_COOL) - st['cm']) / st['cs']
        temp_feat = np.stack(
            [np.stack([tz[idx - k], hz[idx - k], cz[idx - k]], axis=-1) for k in offs],
            axis=1).astype(np.float32)
    else:
        temp_feat = np.stack([tz[idx - k] for k in offs], axis=1)[..., None].astype(np.float32)
    if precip_lag:
        precip_feat = np.stack([pz[idx - k] for k in range(N + 1)], axis=1).astype(np.float32)
    else:
        precip_feat = pz[idx][:, None].astype(np.float32)
    target = load[idx].astype(np.float32)
    dn, dp = hol_dist(series['hol'])
    hd_cols = []
    if use_holdist:
        hd_cols += [dn[idx], dp[idx]]
    if holcount:
        hv = series['hol'].astype(np.float32)
        cs = np.concatenate([[0.0], np.cumsum(hv)])
        hd_cols.append(((cs[idx + 73] - cs[idx - 72]) / 145.0).astype(np.float32))
    if christmas:
        mo = series['month']; Lm = len(mo); xm = np.zeros(Lm, np.float32)
        i = 0
        while i < Lm:
            if mo[i] == 11:                     # December run -> flag last 8 days
                j = i
                while j < Lm and mo[j] == 11: j += 1
                xm[max(i, j - 192):j] = 1.0
                i = j
            elif mo[i] == 0:                    # January run -> flag first 2 days
                j = i
                while j < Lm and mo[j] == 0: j += 1
                xm[i:min(j, i + 48)] = 1.0
                i = j
            else:
                i += 1
        hd_cols.append(xm[idx])
    holdist = (np.stack(hd_cols, axis=1).astype(np.float32) if hd_cols
               else np.zeros((len(idx), 0), np.float32))
    hour_t = series['hour'][idx]
    lin = np.stack([load[idx - 168],
                    series['hol'][idx - 168].astype(np.float64),
                    np.sin(2 * np.pi * hour_t / 24),
                    np.cos(2 * np.pi * hour_t / 24)], axis=1).astype(np.float32)  # (M,4)
    return dict(cat=cat, load=load_wk, temp=temp_feat, precip=precip_feat, y=target, lin=lin, holdist=holdist)

# ---------------------------------------------------------------------------
def perm_matrix(n):
    r = int(np.floor(np.sqrt(n))); c = int(np.ceil(n / r))
    perm = np.arange(r * c).reshape(r, c).T.flatten()
    perm = perm[perm < n]
    return torch.tensor(np.eye(n, dtype=np.float32)[perm])

CAT_OFF = torch.tensor([0, 24, 31, 43])  # hour,dow,month,holiday ; table size 45

def make_cnn(cin, preset, F):
    if preset == 'wide':
        L=[nn.Conv2d(cin,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,64,3,padding=1),nn.ReLU()]; oc,p=64,4
    elif preset == 'deep':
        L=[nn.Conv2d(cin,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU()]; oc,p=32,4
    elif preset == 'bn':
        L=[nn.Conv2d(cin,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU()]; oc,p=32,4
    elif preset == 'k5':
        L=[nn.Conv2d(cin,16,5,padding=2),nn.ReLU(),nn.Conv2d(16,32,5,padding=2),nn.ReLU()]; oc,p=32,4
    elif preset == 'pool6':
        L=[nn.Conv2d(cin,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.ReLU()]; oc,p=32,6
    elif preset == 'k5np':
        L=[nn.Conv2d(cin,16,5,padding=2),nn.ReLU(),nn.Conv2d(16,32,5,padding=2),nn.ReLU()]
        return nn.Sequential(*L), 32*F*F   # no pooling, full flatten
    else:  # base
        L=[nn.Conv2d(cin,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.ReLU()]; oc,p=32,4
    L.append(nn.AdaptiveAvgPool2d((p,p)))
    return nn.Sequential(*L), oc*p*p

class EAPCRLag(nn.Module):
    def __init__(self, n_temp, n_precip, d=32, dropout=0.2, use_linear=False, temp_in=1, n_load=1, mlp_branch=False, n_extra_hol=0, n_holdist=0, qkv_heads=0, cnn='base', randperm=0, strides=(), addres=False):
        super().__init__()
        self.use_linear = use_linear
        if use_linear:
            self.lin_head = (nn.Sequential(nn.Linear(4, 32), nn.ReLU(),
                                           nn.Dropout(dropout), nn.Linear(32, 1))
                             if mlp_branch else nn.Linear(4, 1))
        n_cat = 4 + n_extra_hol
        self.cat_table = nn.Embedding(45 + 2 * n_extra_hol, d)
        self.register_buffer('cat_off', torch.tensor([0,24,31,43] + [45 + 2*k for k in range(n_extra_hol)]))
        self.load_emb   = nn.Linear(1, d)   # shared across all historical loads
        self.temp_emb   = nn.Linear(temp_in, d)   # shared; temp_in=1 raw or 3 [temp,HDD,CDD]
        self.precip_emb = nn.Linear(1, d)   # shared across precip now(+lags)
        self.use_holdist = n_holdist > 0
        if n_holdist > 0:
            self.holdist_emb = nn.Linear(1, d)   # shared over holiday-proximity feats
        F = n_cat + n_load + n_temp + n_precip + n_holdist
        self.F = F
        self.register_buffer('P', perm_matrix(F))
        self.qkv_heads = qkv_heads; self.emb_d = d
        if qkv_heads > 0:
            self.Wq = nn.Linear(d, d * qkv_heads, bias=False)
            self.Wk = nn.Linear(d, d * qkv_heads, bias=False)
        conv_in = qkv_heads if qkv_heads > 0 else 1
        self.randperm = randperm
        self.strides = list(strides)
        for k, sst in enumerate(self.strides):
            perm = [(i * sst) % F for i in range(F)]
            assert len(set(perm)) == F, f'stride {sst} not coprime with F={F}'
            self.register_buffer(f'Ps{k}', torch.eye(F)[perm])
        n_views = 2 + randperm + len(self.strides)
        self.convs = nn.ModuleList()
        for _ in range(n_views):
            cnv, flat = make_cnn(conv_in, cnn, F)
            self.convs.append(cnv)
        for r in range(randperm):
            self.register_buffer(f'Pr{r}', torch.eye(F)[torch.randperm(F)])
        self.fc = nn.Sequential(nn.Linear(flat * n_views, 64), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(64, 1))
        self.addres = addres
        if addres:
            self.res_proj = nn.Linear(d, 1)   # per-feature additive (GLM-style)
        else:
            self.res = nn.Sequential(nn.Linear(F * d, 64), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(64, 1))
        self.w = nn.Parameter(torch.tensor(0.0))

    def forward(self, cat, load, temp, precip, holdist=None, lin=None):
        ce = self.cat_table(cat + self.cat_off)          # (B,4,d)
        le = self.load_emb(load.unsqueeze(-1))           # load:(B,n_load) -> (B,n_load,d)
        te = self.temp_emb(temp)                         # temp:(B,n_temp,temp_in) -> (B,n_temp,d)
        pe = self.precip_emb(precip.unsqueeze(-1))       # (B,n_precip,d)
        parts = [ce, le, te, pe]
        if self.use_holdist and holdist is not None:
            parts.append(self.holdist_emb(holdist.unsqueeze(-1)))   # (B,2,d)
        E = torch.cat(parts, dim=1)           # (B,F,d)
        if self.qkv_heads > 0:
            B_, F_, _ = E.shape
            Q = self.Wq(E).view(B_, F_, self.qkv_heads, self.emb_d)
            K = self.Wk(E).view(B_, F_, self.qkv_heads, self.emb_d)
            A = torch.einsum('bfhd,bghd->bhfg', Q, K) / (self.emb_d ** 0.5)   # (B,heads,F,F)
        else:
            A = torch.bmm(E, E.transpose(1, 2)).unsqueeze(1)  # (B,1,F,F)
        perms = ([None, self.P] + [getattr(self, f'Pr{r}') for r in range(self.randperm)]
                 + [getattr(self, f'Ps{k}') for k in range(len(self.strides))])
        outs = [cnv(torch.tanh(A if Pm is None else Pm @ A @ Pm.t())).flatten(1)
                for cnv, Pm in zip(self.convs, perms)]
        out = self.fc(torch.cat(outs, 1))
        r = (self.res_proj(E).sum(1) if self.addres else self.res(E.flatten(1)))
        a = torch.sigmoid(self.w)
        delta = (a * out + (1 - a) * r).squeeze(-1)
        if self.use_linear and lin is not None:
            return delta + self.lin_head(lin).squeeze(-1)
        return delta

# ---------------------------------------------------------------------------
def to_tensors(ex):
    return (torch.tensor(ex['cat']), torch.tensor(ex['load']),
            torch.tensor(ex['temp']), torch.tensor(ex['precip']),
            torch.tensor(ex['holdist']),
            torch.tensor(ex['lin']), torch.tensor(ex['y']))

def evaluate(model, t, bs=8192):
    cat, load, temp, precip, holdist, lin, y = t
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(y), bs):
            p = model(cat[i:i+bs].to(DEVICE), load[i:i+bs].to(DEVICE),
                      temp[i:i+bs].to(DEVICE), precip[i:i+bs].to(DEVICE),
                      holdist[i:i+bs].to(DEVICE), lin[i:i+bs].to(DEVICE))
            preds.append(p.cpu())
    pred = torch.cat(preds).numpy()
    yt = y.numpy()
    rmse = float(np.sqrt(((pred - yt) ** 2).mean())) * STD_MW
    mae  = float(np.abs(pred - yt).mean()) * STD_MW
    return rmse, mae

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()


def run(N, precip_lag, d=32, epochs=80, bs=2048, lr=1e-3, patience=8,
        use_linear=False, tune=False, hdd=False, histload=False, mlp_branch=False, histtemp=False, histfuture=False, holctx=False, use_holdist=False, no336=False, holwin48=False, holcount=False, holwin72=False, qkv_heads=0, cnn='base', randperm=0, strides=(), christmas=False, addres=False, tempday=False):
    series = {s: reconstruct(s) for s in ['train', 'dev', 'test']}
    t = series['train']['temp']; p = series['train']['precip']
    st = dict(tm=t.mean(), ts=t.std(), pm=p.mean(), ps=p.std())
    if hdd:
        h = np.maximum(0, T_HEAT - t); c = np.maximum(0, t - T_COOL)
        st.update(hm=h.mean(), hs=h.std() + 1e-8, cm=c.mean(), cs=c.std() + 1e-8)
    ex = {s: build(series[s], N, precip_lag, st, hdd=hdd, histload=histload, histtemp=histtemp, histfuture=histfuture, holctx=holctx, no336=no336, use_holdist=use_holdist, holwin48=holwin48, holcount=holcount, holwin72=holwin72, christmas=christmas, tempday=tempday)
          for s in ['train', 'dev', 'test']}
    n_temp = (N + 1) + (4 if histtemp else 0) + (6 if histfuture else 0) + (4 if tempday else 0)
    n_precip = (N + 1) if precip_lag else 1
    n_load = (3 if no336 else 4) if histload else 1
    temp_in = 3 if hdd else 1
    n_extra_hol = (2 if holctx else 0) + (2 if holwin48 else 0) + (2 if holwin72 else 0)
    n_holdist = (2 if use_holdist else 0) + (1 if holcount else 0) + (1 if christmas else 0)

    dropout = 0.3 if tune else 0.2
    if tune:
        patience = 12; epochs = 80
    print(f'N={N} precip_lag={precip_lag} tune={tune} | F={4+n_load+n_temp+n_precip} | '
          f'train={len(ex["train"]["y"])} dev={len(ex["dev"]["y"])} test={len(ex["test"]["y"])}',
          flush=True)

    tr = to_tensors(ex['train']); dv = to_tensors(ex['dev']); te = to_tensors(ex['test'])
    model = EAPCRLag(n_temp, n_precip, d=d, dropout=dropout, use_linear=use_linear,
                     temp_in=temp_in, n_load=n_load, mlp_branch=mlp_branch, n_extra_hol=n_extra_hol, n_holdist=n_holdist, qkv_heads=qkv_heads, cnn=cnn, randperm=randperm, strides=strides, addres=addres).to(DEVICE)
    if tune:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = None
        ema = EMA(model, decay=0.99)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr); sched = None; ema = None
    lossf = nn.MSELoss()
    cat, load, temp, precip, holdist, lin, y = tr
    M = len(y); best_dev = 1e9; best_state = None; pc = 0
    t0 = time.time()

    def eval_split(t):
        if ema is None:
            return evaluate(model, t)
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow)
        r = evaluate(model, t)
        model.load_state_dict(backup)
        return r

    for ep in range(epochs):
        model.train(); perm = torch.randperm(M)
        for i in range(0, M, bs):
            b = perm[i:i+bs]
            opt.zero_grad()
            p = model(cat[b].to(DEVICE), load[b].to(DEVICE),
                      temp[b].to(DEVICE), precip[b].to(DEVICE), holdist[b].to(DEVICE), lin[b].to(DEVICE))
            loss = lossf(p, y[b].to(DEVICE))
            loss.backward(); opt.step()
            if ema is not None:
                ema.update(model)
        if sched is not None:
            sched.step()
        dev_rmse, dev_mae = eval_split(dv)
        if dev_rmse < best_dev - 1e-4:                 # select by dev RMSE
            best_dev = dev_rmse
            src = ema.shadow if ema is not None else model.state_dict()
            best_state = {k: v.detach().cpu().clone() for k, v in src.items()}; pc = 0
        else:
            pc += 1
        if (ep + 1) % 5 == 0 or pc == 0:
            print(f'  ep{ep+1:02d} dev_rmse={dev_rmse:.2f} (best {best_dev:.2f}) {time.time()-t0:.0f}s', flush=True)
        if pc >= patience:
            print(f'  early stop at ep{ep+1}', flush=True); break
    model.load_state_dict(best_state)
    print(f'  sigma(w)={torch.sigmoid(model.w).item():.3f}', flush=True)
    te_rmse, te_mae = evaluate(model, te)
    dv_rmse, dv_mae = evaluate(model, dv)
    print(f'  >>> N={N} precip_lag={precip_lag} tune={tune}  TEST rmse={te_rmse:.2f} mae={te_mae:.2f} | dev rmse={dv_rmse:.2f} | {time.time()-t0:.0f}s', flush=True)
    return dict(N=N, precip_lag=precip_lag, linear=use_linear, tune=tune, F=4+n_load+n_temp+n_precip,
                test_rmse=round(te_rmse,2), test_mae=round(te_mae,2),
                dev_rmse=round(dv_rmse,2), dev_mae=round(dv_mae,2),
                time_s=round(time.time()-t0,1))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=24)
    ap.add_argument('--precip-lag', action='store_true')
    ap.add_argument('--linear', action='store_true', help='add linear baseline branch')
    ap.add_argument('--tune', action='store_true', help='AdamW+wd, dropout0.3, cosine, EMA, patience12')
    ap.add_argument('--hdd', action='store_true', help='add HDD/CDD to temperature embedding')
    ap.add_argument('--histload', action='store_true', help='add 2wk-ago and last-week +-1h loads')
    ap.add_argument('--mlp', action='store_true', help='make the linear branch an MLP')
    ap.add_argument('--histtemp', action='store_true', help='add last-week/2-week anchor temps')
    ap.add_argument('--histfuture', action='store_true', help='add future temps i+1..i+6')
    ap.add_argument('--holctx', action='store_true', help='add holiday at i-24 and i+24')
    ap.add_argument('--holdist', action='store_true', help='add signed hours-to-nearest-holiday feats')
    ap.add_argument('--no336', action='store_true', help='drop the 2-week-ago load')
    ap.add_argument('--holwin48', action='store_true', help='add hol(i-48),hol(i+48)')
    ap.add_argument('--holcount', action='store_true', help='add holiday fraction in +-72h')
    ap.add_argument('--holwin72', action='store_true', help='add hol(i-72),hol(i+72)')
    ap.add_argument('--qkv', type=int, default=0, help='multi-head QK interaction (num heads)')
    ap.add_argument('--cnn', type=str, default='base', help='base|wide|deep|bn|k5|pool6')
    ap.add_argument('--randperm', type=int, default=0, help='num extra random permutation views')
    ap.add_argument('--strides', type=str, default='', help='comma-sep stride perms, e.g. 3,5')
    ap.add_argument('--christmas', action='store_true', help='add year-end special period flag')
    ap.add_argument('--addres', action='store_true', help='per-feature additive residual')
    ap.add_argument('--d', type=int, default=32, help='embedding dim')
    ap.add_argument('--tempday', action='store_true', help='temp at i+-24, i+-48')
    ap.add_argument('--sweep', action='store_true', help='run full N sweep + precip ablation')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    print(f'Device: {DEVICE}', flush=True)

    rows = []
    if args.sweep:
        for N in [6, 12, 24, 48]:
            rows.append(run(N, precip_lag=False))
        # precip ablation at N=24
        rows.append(run(24, precip_lag=True))
    else:
        rows.append(run(args.N, precip_lag=args.precip_lag, d=args.d, use_linear=args.linear,
                        tune=args.tune, hdd=args.hdd, histload=args.histload, mlp_branch=args.mlp, histtemp=args.histtemp, histfuture=args.histfuture, holctx=args.holctx, use_holdist=args.holdist, no336=args.no336, holwin48=args.holwin48, holcount=args.holcount, holwin72=args.holwin72, qkv_heads=args.qkv, cnn=args.cnn, randperm=args.randperm,
                        strides=tuple(int(x) for x in args.strides.split(',') if x), christmas=args.christmas, addres=args.addres, tempday=args.tempday))

    import pandas as pd
    df = pd.DataFrame(rows)
    path = OUT / 'task6_eapcr_lag.csv'
    if path.exists() and not args.sweep:
        old = pd.read_csv(path); df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    print('\n', df.to_string(index=False))
    print(f'saved -> {path}')

