import math
import os
import time
import numpy as np
import pandas as pd
T_IMPORT = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = 0.001
N_FOLDS = 5
SEED = 20261120
VERBOSE = bool(os.environ.get('SB_VERBOSE'))
TABICL_CKPT = os.path.join(HERE, 'tabicl-classifier-v2-20260212.ckpt')
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    except Exception:
        pass
    if DEVICE.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
except Exception:
    _TORCH = False
    DEVICE = None
KNOWN_COST = {19846: 12 * 19846 * 1.6, 6927: 76 * 6927, 10349: 213 * 10349}
CLOCK = {'done': set()}
MODE = os.environ.get('SB_MODE', 'hybrid')
CLOCK_SCALE = float(os.environ.get('SB_CLOCK_SCALE', '1'))
HONEST_NN = os.environ.get('SB_HONEST', '0') == '1'

def log(*a):
    if VERBOSE:
        print('[v3 %6.1fs]' % (time.time() - T_IMPORT), *a, flush=True)

def _isna(v):
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except Exception:
        return False

def options_for(schema, item):
    rec = schema['items'][item]
    vals = [str(v) for v in rec['values']]
    if rec.get('gate'):
        vals.append(str(schema.get('gated_value', 'NA_GATED')))
    return vals

def floor_mix(p):
    k = p.shape[-1]
    p = p / np.maximum(p.sum(-1, keepdims=True), 1e-300)
    return FLOOR + (1.0 - k * FLOOR) * p

def marginal(codes, k):
    c = np.bincount(codes[codes >= 0], minlength=k)[:k].astype(float) + 0.5
    return c / c.sum()

class Data:

    def __init__(self, frame, schema):
        items = [n for n, r in schema['items'].items() if r['class'] in ('GIVEN', 'PREDICT') and n in frame.columns]
        self.given = [n for n in items if schema['items'][n]['class'] == 'GIVEN']
        self.targets = [n for n in items if schema['items'][n]['class'] == 'PREDICT']
        self.ks = [len(options_for(schema, t)) for t in self.targets]
        self.J, self.kmax = (len(self.targets), max(self.ks))
        self.blank = frame[self.targets].isna().to_numpy()
        self.hidden = np.where(self.blank.any(1))[0]
        self.visible = np.where(~self.blank.all(1))[0]
        n = len(frame)
        self.gcodes = np.zeros((n, max(1, len(self.given))), np.int64)
        self.gcard = []
        for c, g in enumerate(self.given):
            opts = options_for(schema, g)
            idx = {v: i for i, v in enumerate(opts)}
            col = frame[g].to_numpy(dtype=object)
            self.gcodes[:, c] = [len(opts) if _isna(v) else idx.get(str(v), len(opts)) for v in col]
            self.gcard.append(len(opts) + 1)
        if not self.given:
            self.gcard = [1]
        blocks, owner = ([], [])
        for c in range(len(self.gcard)):
            oh = np.zeros((n, self.gcard[c]), np.float32)
            oh[np.arange(n), self.gcodes[:, c]] = 1.0
            keep = oh.sum(0) > 0
            blocks.append(oh[:, keep])
            owner += [c] * int(keep.sum())
        self.X = np.concatenate(blocks, 1)
        self.owner = np.array(owner, np.int64)
        self.Y = np.full((n, self.J), -1, np.int64)
        for j, t in enumerate(self.targets):
            idx = {v: i for i, v in enumerate(options_for(schema, t))}
            col = frame[t].to_numpy(dtype=object)
            self.Y[:, j] = [-1 if _isna(v) else idx.get(str(v), -1) for v in col]
        self.schema = schema
        self.given_gate = {}
        for j, t in enumerate(self.targets):
            g = schema['items'][t].get('gate')
            if g and g.get('parent') in self.given:
                c = self.given.index(g['parent'])
                popts = options_for(schema, g['parent'])
                open_codes = [i for i, v in enumerate(popts) if v in set(map(str, g['observed_if']))]
                self.given_gate[j] = (c, np.array(open_codes, np.int64))
if _TORCH:

    class MultiHead(nn.Module):

        def __init__(self, d_in, ks, hidden=0, depth=2, dropout=0.3):
            super().__init__()
            kmax, total = (max(ks), sum(ks))
            layers, d = ([], d_in)
            for _ in range(depth if hidden else 0):
                layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
                d = hidden
            self.trunk = nn.Sequential(*layers)
            self.head = nn.Linear(d, total)
            idx = np.full((len(ks), kmax), total, np.int64)
            mask = np.zeros((len(ks), kmax), bool)
            off = 0
            for j, k in enumerate(ks):
                idx[j, :k] = np.arange(off, off + k)
                mask[j, :k] = True
                off += k
            self.register_buffer('idx', torch.from_numpy(idx))
            self.register_buffer('pad', torch.from_numpy(~mask))

        def forward(self, x):
            flat = self.head(self.trunk(x))
            flat = torch.cat([flat, torch.zeros_like(flat[:, :1])], 1)
            return F.log_softmax(flat[:, self.idx].masked_fill(self.pad, -1000000000.0), -1)

def fit_nn(x_tr, y_tr, x_va, y_va, x_te, ks, cfg, seed, deadline):
    torch.manual_seed(seed)
    J = len(ks)
    model = MultiHead(x_tr.shape[1], ks, cfg['hidden'], cfg['depth'], cfg['dropout']).to(DEVICE)
    with torch.no_grad():
        model.head.bias.copy_(torch.tensor(np.concatenate([np.log(marginal(y_tr[:, j], k)) for j, k in enumerate(ks)]), dtype=torch.float32))
        model.head.weight.mul_(0.1)
    decay = [p for n_, p in model.named_parameters() if n_ != 'head.bias']
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': cfg['wd']}, {'params': [model.head.bias], 'weight_decay': 0.0}], lr=cfg['lr'])
    xt, yt = (torch.from_numpy(x_tr).to(DEVICE), torch.from_numpy(y_tr).to(DEVICE))
    xv, yv = (torch.from_numpy(x_va).to(DEVICE), torch.from_numpy(y_va).to(DEVICE))
    xe = torch.from_numpy(x_te).to(DEVICE)
    ot, ov = (yt >= 0, yv >= 0)
    yvc = yv.clamp(min=0)
    nv = ov.sum(0).clamp(min=1).float()
    n, bs, epochs = (xt.shape[0], cfg['batch'], cfg['epochs'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=epochs * max(1, math.ceil(n / bs)), pct_start=0.15)
    best, best_v, best_e, stale = (None, None, None, 0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            lp = model(xt[b])
            ob = ot[b]
            ll = lp.gather(-1, yt[b].clamp(min=0).unsqueeze(-1)).squeeze(-1)
            loss = -(ll * ob).sum() / ob.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            lpv = model(xv)
            vloss = -(lpv.gather(-1, yvc.unsqueeze(-1)).squeeze(-1) * ov).sum(0) / nv
            if best is None:
                best, best_v, best_e = (vloss.clone(), lpv.clone(), model(xe).clone())
            else:
                better = vloss < best - 1e-06
                if better.any():
                    lpe = model(xe)
                    best_v[:, better] = lpv[:, better]
                    best_e[:, better] = lpe[:, better]
                    best = torch.where(better, vloss, best)
                    stale = 0
                else:
                    stale += 1
        if stale >= cfg['patience'] or time.time() > deadline:
            break
    return (best_v.exp().cpu().numpy(), best_e.exp().cpu().numpy())
NN_CONFIGS = [dict(name='lr', hidden=0, depth=0, dropout=0.0, lr=0.03, wd=0.0001, batch=512, epochs=40, patience=6, seeds=1), dict(name='mlp', hidden=384, depth=2, dropout=0.35, lr=0.003, wd=0.01, batch=256, epochs=40, patience=8, seeds=4)]

def member_nn(D, fold, cfg, deadline):
    V, H = (D.visible, D.hidden)
    xv, yv, xh = (D.X[V], D.Y[V], D.X[H])
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    hid = np.zeros((len(H), D.J, D.kmax), np.float32)
    runs = 0
    for s in range(cfg['seeds']):
        if s > 0 and time.time() > deadline:
            break
        o = np.zeros_like(oof)
        h = np.zeros_like(hid)
        for f in range(N_FOLDS):
            tr, va = (np.where(fold != f)[0], np.where(fold == f)[0])
            sd = SEED + 1000 * s + 17 * f + 7919 * len(cfg['name'])
            if HONEST_NN:
                rs = np.random.RandomState(sd)
                stop_mask = rs.random_sample(len(tr)) < 0.15
                fit_r, stop_r = (tr[~stop_mask], tr[stop_mask])
                _, pe = fit_nn(xv[fit_r], yv[fit_r], xv[stop_r], yv[stop_r], np.concatenate([xv[va], xh]), D.ks, cfg, sd, deadline)
                o[va] = pe[:len(va)]
                h += pe[len(va):] / N_FOLDS
            else:
                pv, pe = fit_nn(xv[tr], yv[tr], xv[va], yv[va], xh, D.ks, cfg, sd, deadline)
                o[va] = pv
                h += pe / N_FOLDS
            if time.time() > deadline and f < N_FOLDS - 1:
                break
        else:
            oof += o
            hid += h
            runs += 1
            continue
        break
    if runs == 0:
        return None
    return (oof / runs, hid / runs)

def member_backoff(D, fold, deadline, depth=3, alpha=6.0):
    V, H = (D.visible, D.hidden)
    G = D.gcodes
    nc = G.shape[1]

    def fit_predict(tr_rows, ev_rows_list):
        outs = [np.zeros((len(e), D.J, D.kmax), np.float32) for e in ev_rows_list]
        for j, k in enumerate(D.ks):
            y = D.Y[tr_rows, j]
            ok = y >= 0
            yt, Gt = (y[ok], G[tr_rows][ok])
            m = marginal(y, k)
            mi = []
            for c in range(nc):
                tab = np.zeros((D.gcard[c], k))
                np.add.at(tab, (Gt[:, c], yt), 1.0)
                pj = tab / max(tab.sum(), 1)
                px, py = (pj.sum(1, keepdims=True), pj.sum(0, keepdims=True))
                with np.errstate(divide='ignore', invalid='ignore'):
                    t = pj * np.log(pj / (px * py))
                mi.append(np.nansum(t) - 0.5 * (D.gcard[c] - 1) * (k - 1) / max(len(yt), 1))
            cols = list(np.argsort(mi)[::-1][:depth])
            if j in D.given_gate:
                c0 = D.given_gate[j][0]
                cols = [c0] + [c for c in cols if c != c0][:depth - 1]
            for o, ev in zip(outs, ev_rows_list):
                Ge = G[ev]
                p = np.tile(m, (len(ev), 1))
                key_t = np.zeros(len(yt), np.int64)
                key_e = np.zeros(len(ev), np.int64)
                for c in cols:
                    key_t = key_t * D.gcard[c] + Gt[:, c]
                    key_e = key_e * D.gcard[c] + Ge[:, c]
                    uk, inv = np.unique(key_t, return_inverse=True)
                    cnt = np.zeros((len(uk), k))
                    np.add.at(cnt, (inv, yt), 1.0)
                    pos = np.searchsorted(uk, key_e)
                    pos = np.minimum(pos, len(uk) - 1)
                    hit = uk[pos] == key_e
                    ce = np.where(hit[:, None], cnt[pos], 0.0)
                    p = (ce + alpha * p) / (ce.sum(1, keepdims=True) + alpha)
                o[:, j, :k] = p
        return outs
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    for f in range(N_FOLDS):
        tr, va = (np.where(fold != f)[0], np.where(fold == f)[0])
        oof[va] = fit_predict(V[tr], [V[va]])[0]
        if time.time() > deadline:
            return None
    hid = fit_predict(V, [H])[0]
    return (oof, hid)
from math import lgamma as _lg
_LGAMMA = np.vectorize(_lg, otypes=[float])

def _gammaln(x):
    try:
        from scipy.special import gammaln
        return gammaln(x)
    except Exception:
        return _LGAMMA(x)

def member_backoff_eb(D, fold, deadline, depth=4, alphas=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)):
    V, H = (D.visible, D.hidden)
    G = D.gcodes
    nc = G.shape[1]
    A = np.array(alphas, float)

    def fit_predict(tr_rows, ev_rows):
        out = np.zeros((len(ev_rows), D.J, D.kmax), np.float32)
        for j, k in enumerate(D.ks):
            y = D.Y[tr_rows, j]
            ok = y >= 0
            yt, Gt = (y[ok], G[tr_rows][ok])
            m0 = marginal(y, k)
            mi = []
            for c in range(nc):
                tab = np.zeros((D.gcard[c], k))
                np.add.at(tab, (Gt[:, c], yt), 1.0)
                pj = tab / max(tab.sum(), 1)
                px, py = (pj.sum(1, keepdims=True), pj.sum(0, keepdims=True))
                with np.errstate(divide='ignore', invalid='ignore'):
                    t = pj * np.log(pj / (px * py))
                mi.append(np.nansum(t) - 0.5 * (D.gcard[c] - 1) * (k - 1) / max(len(yt), 1))
            cols = list(np.argsort(mi)[::-1][:depth])
            if j in D.given_gate:
                c0 = D.given_gate[j][0]
                cols = [c0] + [c for c in cols if c != c0][:depth - 1]
            Ge = G[ev_rows]
            pt = np.tile(m0, (len(yt), 1))
            pe = np.tile(m0, (len(ev_rows), 1))
            kt = np.zeros(len(yt), np.int64)
            ke = np.zeros(len(ev_rows), np.int64)
            for c in cols:
                kt = kt * D.gcard[c] + Gt[:, c]
                ke = ke * D.gcard[c] + Ge[:, c]
                uk, inv = np.unique(kt, return_inverse=True)
                cnt = np.zeros((len(uk), k))
                np.add.at(cnt, (inv, yt), 1.0)
                base = np.zeros((len(uk), k))
                base[inv] = pt
                N = cnt.sum(1)
                ev = []
                for a in A:
                    am = np.maximum(a * base, 1e-12)
                    ev.append(np.sum(_gammaln(a) - _gammaln(N + a)) + np.sum(_gammaln(cnt + am) - _gammaln(am)))
                a = A[int(np.argmax(ev))]
                post = (cnt + a * base) / (N[:, None] + a)
                pt = post[inv]
                pos = np.minimum(np.searchsorted(uk, ke), len(uk) - 1)
                hit = uk[pos] == ke
                pe = np.where(hit[:, None], (cnt[pos] + a * pe) / (N[pos][:, None] + a), pe)
            out[:, j, :k] = pe
        return out
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    for f in range(N_FOLDS):
        tr, va = (np.where(fold != f)[0], np.where(fold == f)[0])
        oof[va] = fit_predict(V[tr], V[va])
        if time.time() > deadline:
            return None
    return (oof, fit_predict(V, H))

def member_aode(D, fold, deadline, m_min=30, taus=(0.25, 0.4, 0.6, 0.8, 1.0)):
    V, H = (D.visible, D.hidden)
    G = D.gcodes
    nc = G.shape[1]
    L = D.gcard

    def log_joint(tr_rows, ev_rows, j, k):
        y = D.Y[tr_rows, j]
        ok = y >= 0
        yt, Gt = (y[ok], G[tr_rows][ok])
        Ge = G[ev_rows]
        N = len(yt)
        terms = []
        for c in range(nc):
            n_c = np.bincount(Gt[:, c], minlength=L[c])
            n_yc = np.bincount(yt * L[c] + Gt[:, c], minlength=k * L[c]).reshape(k, L[c])
            lp = np.log((n_yc + 1.0) / (N + k * L[c]))[:, Ge[:, c]].T
            for c2 in range(nc):
                if c2 == c:
                    continue
                idx = (yt * L[c] + Gt[:, c]) * L[c2] + Gt[:, c2]
                n3 = np.bincount(idx, minlength=k * L[c] * L[c2]).reshape(k, L[c], L[c2])
                cond = np.log((n3 + 1.0) / (n_yc[:, :, None] + L[c2]))
                lp = lp + cond[:, Ge[:, c], Ge[:, c2]].T
            usable = n_c[Ge[:, c]] >= m_min
            terms.append(np.where(usable[:, None], lp, -np.inf))
        T = np.stack(terms, 0)
        allbad = ~np.isfinite(T).any(0).any(-1)
        if allbad.any():
            T[:, allbad] = np.where(np.isfinite(T[:, allbad]), T[:, allbad], 0.0)
        mx = np.max(np.where(np.isfinite(T), T, -1e+300), 0)
        s = np.where(np.isfinite(T), np.exp(T - mx[None]), 0.0).sum(0)
        return mx + np.log(np.maximum(s, 1e-300))

    def to_prob(lj, tau):
        z = tau * (lj - lj.max(1, keepdims=True))
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)
    lj_oof = [np.zeros((len(V), k)) for k in D.ks]
    for f in range(N_FOLDS):
        tr, va = (np.where(fold != f)[0], np.where(fold == f)[0])
        for j, k in enumerate(D.ks):
            lj_oof[j][va] = log_joint(V[tr], V[va], j, k)
        if time.time() > deadline:
            return None
    yv = D.Y[V]
    best_tau, best_l = (1.0, -np.inf)
    for tau in taus:
        tot = 0.0
        for j, k in enumerate(D.ks):
            ok = yv[:, j] >= 0
            p = floor_mix(to_prob(lj_oof[j][ok], tau))
            tot += np.log(p[np.arange(ok.sum()), yv[ok, j]]).sum()
        if tot > best_l:
            best_tau, best_l = (tau, tot)
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    hid = np.zeros((len(H), D.J, D.kmax), np.float32)
    for j, k in enumerate(D.ks):
        oof[:, j, :k] = to_prob(lj_oof[j], best_tau)
        hid[:, j, :k] = to_prob(log_joint(V, H, j, k), best_tau)
    log('aode tau', best_tau)
    return (oof, hid)

def member_dpmpm(D, fold, deadline, Z=40, restarts=3, iters=150, a_pi=1.0, b_phi=0.5):
    V, H = (D.visible, D.hidden)
    dev = DEVICE if _TORCH else None
    n = D.X.shape[0]
    ks = D.ks
    starts = np.cumsum([0] + ks[:-1])
    tot = int(sum(ks))
    Yoh = np.zeros((n, tot), np.float32)
    for j, k in enumerate(ks):
        ok = D.Y[:, j] >= 0
        Yoh[np.where(ok)[0], starts[j] + D.Y[ok, j]] = 1.0
    Xg = torch.from_numpy(D.X).to(dev)
    gown = torch.from_numpy(D.owner).to(dev)
    item_of = torch.from_numpy(np.repeat(np.arange(D.J), ks)).to(dev)
    Yall = torch.from_numpy(Yoh).to(dev)

    def seg_norm(M, owner, ngroups):
        den = torch.zeros(M.shape[0], ngroups, device=dev).index_add_(1, owner, M)
        return M / den[:, owner].clamp_min(1e-30)
    ng = int(D.owner.max()) + 1

    def fit(mask_rows, seed):
        g = torch.Generator(device='cpu').manual_seed(seed)
        Yobs = Yall.clone()
        Yobs[mask_rows] = 0.0
        R = torch.rand(n, Z, generator=g).to(dev)
        R = R / R.sum(1, keepdim=True)
        for it in range(iters):
            pi = R.sum(0) + a_pi
            pi = pi / pi.sum()
            phi = seg_norm(R.T @ Xg + b_phi, gown, ng)
            psi = seg_norm(R.T @ Yobs + b_phi, item_of, D.J)
            lr = torch.log(pi)[None, :] + Xg @ torch.log(phi).T + Yobs @ torch.log(psi).T
            R = torch.softmax(lr, 1)
            if time.time() > deadline:
                break
        rows = torch.as_tensor(mask_rows, device=dev)
        lz = torch.log(pi)[None, :] + Xg[rows] @ torch.log(phi).T
        pz = torch.softmax(lz, 1)
        return (pz @ psi).cpu().numpy()

    def unflat(P):
        out = np.zeros((P.shape[0], D.J, D.kmax), np.float32)
        for j, k in enumerate(ks):
            out[:, j, :k] = P[:, starts[j]:starts[j] + k]
        return out
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    for f in range(N_FOLDS):
        va = V[fold == f]
        mask = np.concatenate([va, H])
        acc = 0
        for r in range(restarts):
            acc = acc + fit(mask, SEED + 31 * f + r)[:len(va)]
        oof[fold == f] = unflat(acc / restarts)
        if time.time() > deadline:
            return None
    acc = 0
    for r in range(restarts):
        acc = acc + fit(H, SEED + 999 + r)
    return (oof, unflat(acc / restarts))

def member_irt(D, fold, deadline, dim=2, grid=21, steps=500, lr=0.05):
    V, H = (D.visible, D.hidden)
    dev = DEVICE
    n = D.X.shape[0]
    ks = D.ks
    starts = np.cumsum([0] + ks[:-1])
    tot = int(sum(ks))
    gated = [bool(D.schema['items'][t].get('gate')) for t in D.targets]
    Yoh = np.zeros((n, tot), np.float32)
    for j, k in enumerate(ks):
        ok = D.Y[:, j] >= 0
        if gated[j]:
            ok &= D.Y[:, j] != k - 1
        Yoh[np.where(ok)[0], starts[j] + D.Y[ok, j]] = 1.0
    na_cols = np.array([starts[j] + ks[j] - 1 for j in range(D.J) if gated[j]], np.int64)
    Xg = torch.from_numpy(D.X).to(dev)
    Yall = torch.from_numpy(Yoh).to(dev)
    Dg = Xg.shape[1]
    ng = int(D.owner.max()) + 1
    groups = torch.from_numpy(np.concatenate([D.owner, ng + np.repeat(np.arange(D.J), ks)])).to(dev)
    G = ng + D.J
    na_mask = torch.zeros(Dg + tot, dtype=torch.bool, device=dev)
    if len(na_cols):
        na_mask[Dg + torch.from_numpy(na_cols).to(dev)] = True
    g1 = np.linspace(-3.5, 3.5, grid)
    mesh = np.stack(np.meshgrid(*[g1] * dim, indexing='ij'), -1).reshape(-1, dim)
    lw = -0.5 * (mesh ** 2).sum(1)
    lw = lw - lw.max()
    lw = lw - np.log(np.exp(lw).sum())
    T = torch.tensor(mesh, dtype=torch.float32, device=dev)
    LW = torch.tensor(lw, dtype=torch.float32, device=dev)
    tidx = {t: j for j, t in enumerate(D.targets)}
    parent = {}
    for j, t in enumerate(D.targets):
        g = D.schema['items'][t].get('gate')
        if not g:
            continue
        par = g.get('parent')
        openv = set(map(str, g.get('observed_if', [])))
        if par in tidx:
            popts = options_for(D.schema, par)
            parent[j] = ('P', tidx[par], np.array([v in openv for v in popts], float))
        elif par in D.given:
            c = D.given.index(par)
            popts = options_for(D.schema, par)
            parent[j] = ('G', c, np.array([v in openv for v in popts] + [False], float))
    order, seen = ([], set())

    def visit(j):
        if j in seen:
            return
        seen.add(j)
        if j in parent and parent[j][0] == 'P':
            visit(parent[j][1])
        order.append(j)
    for j in range(D.J):
        visit(j)

    def seg_logsoftmax(L):
        L = L.masked_fill(na_mask[None, :], -30.0)
        mx = torch.zeros(L.shape[0], G, device=dev).index_reduce_(1, groups, L, 'amax', include_self=False)
        z = L - mx[:, groups]
        den = torch.zeros(L.shape[0], G, device=dev).index_add_(1, groups, z.exp())
        return z - den.log()[:, groups]

    def gate_tables(train_rows):
        tabs = {}
        for j, (kind, src, rule) in parent.items():
            yj = D.Y[train_rows, j]
            okj = yj >= 0
            asked = okj & (yj != ks[j] - 1)
            if kind == 'P':
                pv = D.Y[train_rows, src]
                kp = ks[src]
                okp = okj & (pv >= 0)
                n_v = np.bincount(pv[okp], minlength=kp)[:kp].astype(float)
                a_v = np.bincount(pv[okp & asked], minlength=kp)[:kp].astype(float)
            else:
                pv = D.gcodes[train_rows, src]
                kp = D.gcard[src]
                n_v = np.bincount(pv[okj], minlength=kp)[:kp].astype(float)
                a_v = np.bincount(pv[okj & asked], minlength=kp)[:kp].astype(float)
                rule = np.resize(rule, kp) if len(rule) != kp else rule
            tabs[j] = (a_v + rule) / (n_v + 1.0)
        return tabs

    def fit(mask_rows, train_rows, seed):
        torch.manual_seed(seed)
        Yobs = Yall.clone()
        Yobs[mask_rows] = 0.0
        Zobs = torch.cat([Xg, Yobs], 1)
        b = torch.log(Zobs.sum(0) + 0.5).clone().requires_grad_(True)
        A = (0.3 * torch.randn(Dg + tot, dim, device=dev)).requires_grad_(True)
        opt = torch.optim.Adam([b, A], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            logP = seg_logsoftmax(b[None, :] + T @ A.T)
            ll = Zobs @ logP.T + LW[None, :]
            loss = -torch.logsumexp(ll, 1).mean() + 0.0001 * (A ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if time.time() > deadline:
                break
        tabs = gate_tables(train_rows)
        with torch.no_grad():
            logP = seg_logsoftmax(b[None, :] + T @ A.T)
            cond = logP[:, Dg:].exp().cpu().numpy()
            rows = torch.as_tensor(mask_rows, device=dev)
            post = torch.softmax(Xg[rows] @ logP[:, :Dg].T + LW[None, :], 1).cpu().numpy()
        dist = {}
        out = np.zeros((len(mask_rows), tot), np.float32)
        for j in order:
            k = ks[j]
            cj = cond[:, starts[j]:starts[j] + k].astype(np.float64)
            if gated[j]:
                cj[:, k - 1] = 0.0
            cj /= np.maximum(cj.sum(1, keepdims=True), 1e-30)
            if j in parent and parent[j][0] == 'P':
                askq = dist[parent[j][1]] @ tabs[j]
                dj = cj * askq[:, None]
                dj[:, k - 1] = 1.0 - askq
                dist[j] = dj
                out[:, starts[j]:starts[j] + k] = post @ dj
            elif j in parent:
                c = parent[j][1]
                tab = tabs[j]
                ask_r = tab[np.minimum(D.gcodes[mask_rows, c], len(tab) - 1)]
                pr = post @ cj
                pr = pr * ask_r[:, None]
                pr[:, k - 1] = 1.0 - ask_r
                out[:, starts[j]:starts[j] + k] = pr
                avg = float(ask_r.mean()) if len(ask_r) else 0.5
                dj = cj * avg
                dj[:, k - 1] = 1.0 - avg
                dist[j] = dj
            else:
                dist[j] = cj
                out[:, starts[j]:starts[j] + k] = post @ cj
        return out

    def unflat(P):
        out = np.zeros((P.shape[0], D.J, D.kmax), np.float32)
        for j, k in enumerate(ks):
            out[:, j, :k] = P[:, starts[j]:starts[j] + k]
        return out
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    with torch.enable_grad():
        for f in range(N_FOLDS):
            va = V[fold == f]
            oof[fold == f] = unflat(fit(np.concatenate([va, H]), V[fold != f], SEED + f)[:len(va)])
            if time.time() > deadline:
                return None
        hid = unflat(fit(H, V, SEED + 99))
    return (oof, hid)

def member_knn(D, prior_v, prior_h, deadline):
    V, H = (D.visible, D.hidden)
    dev = DEVICE
    Xv = torch.from_numpy(D.X[V]).to(dev)
    Xh = torch.from_numpy(D.X[H]).to(dev)
    owner = torch.from_numpy(D.owner).to(dev)
    nV = Xv.shape[0]
    ks = D.ks
    starts = np.cumsum([0] + ks[:-1])
    tot = int(sum(ks))
    Yv = np.zeros((nV, tot), np.float32)
    yv = D.Y[V]
    for j, k in enumerate(ks):
        ok = yv[:, j] >= 0
        Yv[np.where(ok)[0], starts[j] + yv[ok, j]] = 1.0
    Yv = torch.from_numpy(Yv).to(dev)
    item_of = torch.from_numpy(np.repeat(np.arange(D.J), ks)).to(dev)
    ycol = torch.from_numpy(np.where(yv >= 0, yv + starts[None, :], -1)).to(dev)
    obs = ycol >= 0
    ycolc = ycol.clamp(min=0)

    def flat(P3):
        return torch.from_numpy(np.concatenate([P3[:, j, :k] for j, k in enumerate(ks)], 1)).to(dev)
    Pv, Ph = (flat(prior_v), flat(prior_h))

    def normalise(S, alpha, prior):
        num = S + alpha * prior
        den = torch.zeros(S.shape[0], D.J, device=dev).index_add_(1, item_of, num)
        return num / den[:, item_of].clamp_min(1e-12)
    nc = int(D.owner.max()) + 1
    log_theta = torch.zeros(nc, device=dev, requires_grad=True)
    log_alpha = torch.tensor(math.log(0.5), device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_theta, log_alpha], lr=0.08)
    g = torch.Generator(device='cpu').manual_seed(SEED)
    probe = torch.randperm(nV, generator=g)[:min(nV, 1024)].to(dev)
    allidx = torch.arange(nV, device=dev)

    def loo_loss(rows, lt, la):
        th = lt.exp()
        sim = Xv[rows] * th[owner][None, :] @ Xv.T - th.sum()
        W = torch.exp(sim).masked_fill(allidx[None, :] == rows[:, None], 0.0)
        P = normalise(W @ Yv, la.exp(), Pv[rows])
        pk = P.gather(1, ycolc[rows]).clamp_min(1e-06)
        return -(torch.log(pk) * obs[rows]).sum() / obs[rows].sum().clamp(min=1)
    best_state, best_val, bad = (log_theta.detach().clone(), float('inf'), 0)
    with torch.enable_grad():
        for it in range(300):
            if time.time() > deadline:
                break
            rows = torch.randperm(nV, generator=g)[:512].to(dev)
            loss = loo_loss(rows, log_theta, log_alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_theta.clamp_(-6.0, 3.0)
            if it % 10 == 9:
                with torch.no_grad():
                    v = float(loo_loss(probe, log_theta, log_alpha))
                if v < best_val - 0.0001:
                    best_val, bad, best_state = (v, 0, log_theta.detach().clone())
                else:
                    bad += 1
                    if bad >= 4:
                        break
    th = best_state.exp()
    tw = th[owner][None, :]
    psum = float(th.sum())
    betas, alphas = ((0.5, 1.0, 2.0, 4.0), (0.05, 0.5, 5.0))
    configs = [(b, a) for b in betas for a in alphas]
    loss = torch.zeros(len(configs), D.J, device=dev)
    kw = torch.tensor(ks, device=dev, dtype=torch.float32)[item_of]
    S_keep_v = {b: [] for b in betas}
    S_keep_h = {b: [] for b in betas}
    step = 1024 if nV < 12000 else 512
    for b in betas:
        for lo in range(0, nV, step):
            if time.time() > deadline:
                return None
            hi = min(lo + step, nV)
            W = torch.exp(b * (Xv[lo:hi] * tw @ Xv.T - psum))
            W[torch.arange(hi - lo, device=dev), torch.arange(lo, hi, device=dev)] = 0.0
            S = W @ Yv
            S_keep_v[b].append(S.half() if S.abs().max() < 60000.0 else S)
            for ai, a in enumerate(alphas):
                P = normalise(S, a, Pv[lo:hi])
                pf = FLOOR + (1 - kw[None, :] * FLOOR) * P
                lp = torch.log(pf.gather(1, ycolc[lo:hi])) * obs[lo:hi]
                loss[configs.index((b, a))] -= lp.sum(0)
        for lo in range(0, Xh.shape[0], step):
            W = torch.exp(b * (Xh[lo:lo + step] * tw @ Xv.T - psum))
            S_keep_h[b].append(W @ Yv)
    best = loss.argmin(0).cpu().numpy()
    oof = np.zeros((nV, D.J, D.kmax), np.float32)
    hid = np.zeros((len(H), D.J, D.kmax), np.float32)
    for ci, (b, a) in enumerate(configs):
        js = np.where(best == ci)[0]
        if not len(js):
            continue
        Sv = torch.cat([s.float() for s in S_keep_v[b]])
        Sh = torch.cat(S_keep_h[b]) if S_keep_h[b] else torch.zeros(0, tot, device=dev)
        Pvv = normalise(Sv, a, Pv).cpu().numpy()
        Phh = normalise(Sh, a, Ph).cpu().numpy() if len(H) else np.zeros((0, tot))
        for j in js:
            s0, k = (starts[j], ks[j])
            oof[:, j, :k] = Pvv[:, s0:s0 + k]
            hid[:, j, :k] = Phh[:, s0:s0 + k]
    log('knn theta', np.round(th.cpu().numpy(), 2).tolist())
    return (oof, hid)

def _gbdt_item(Xc, y, fold, Xh, k, seed, cat_mask):
    import warnings
    from sklearn.ensemble import HistGradientBoostingClassifier
    warnings.filterwarnings('ignore')
    n = len(y)
    oof = np.zeros((n, k), np.float32)
    hid = np.zeros((Xh.shape[0], k), np.float32)
    for f in range(N_FOLDS):
        tr, va = (np.where((fold != f) & (y >= 0))[0], np.where(fold == f)[0])
        ytr = y[tr]
        cls = np.unique(ytr)
        if len(cls) < 2:
            m = np.full(k, 0.5 / (len(ytr) + 0.5 * k))
            if len(cls):
                m[cls[0]] += len(ytr) / (len(ytr) + 0.5 * k)
            oof[va] = m
            hid += m / N_FOLDS
            continue
        bc = np.bincount(ytr)
        rare = bool(bc[bc > 0].min() < 2)
        try:
            clf = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=250, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=not rare, validation_fraction=0.12, n_iter_no_change=15, categorical_features=cat_mask, random_state=seed + f)
            if rare:
                clf.set_params(max_iter=60)
            clf.fit(Xc[tr], ytr)
        except ValueError:
            clf = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=60, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, categorical_features=cat_mask, random_state=seed + f)
            clf.fit(Xc[tr], ytr)
        pv = np.zeros((len(va), k))
        pv[:, clf.classes_] = clf.predict_proba(Xc[va])
        ph = np.zeros((Xh.shape[0], k))
        ph[:, clf.classes_] = clf.predict_proba(Xh)
        oof[va] = 0.995 * pv + 0.005 / k
        hid += (0.995 * ph + 0.005 / k) / N_FOLDS
    return (oof, hid)

def _gbdt_item_safe(*args):
    try:
        return _gbdt_item(*args)
    except Exception:
        return None

def member_gbdt(D, fold, deadline):
    from joblib import Parallel, delayed
    V, H = (D.visible, D.hidden)
    Xc, Xh = (D.gcodes[V].astype(np.float64), D.gcodes[H].astype(np.float64))
    cat_mask = [c < 250 for c in D.gcard]
    if not any(cat_mask):
        cat_mask = None
    n_jobs = max(1, min(8, os.cpu_count() or 1))
    order = list(range(D.J))
    oof = np.zeros((len(V), D.J, D.kmax), np.float32)
    hid = np.zeros((len(H), D.J, D.kmax), np.float32)
    done = np.zeros(D.J, bool)
    chunk = max(n_jobs * 2, 8)

    def go(par):
        for lo in range(0, D.J, chunk):
            if time.time() > deadline:
                break
            js = [j for j in order[lo:lo + chunk] if not done[j]]
            res = par((delayed(_gbdt_item_safe)(Xc, D.Y[V, j], fold, Xh, D.ks[j], SEED + j, cat_mask) for j in js))
            for j, r in zip(js, res):
                if r is None:
                    continue
                o, h = r
                oof[:, j, :D.ks[j]] = o
                hid[:, j, :D.ks[j]] = h
                done[j] = True
    try:
        with Parallel(n_jobs=n_jobs, backend='loky') as par:
            go(par)
    except Exception as e:
        log('gbdt loky failed, threading fallback', repr(e))
        try:
            from threadpoolctl import threadpool_limits
            with threadpool_limits(1), Parallel(n_jobs=n_jobs, backend='threading') as par:
                go(par)
        except Exception as e2:
            log('gbdt threading failed', repr(e2))
    if not done.any():
        return None
    return (oof, hid, done)
_TABICL = {}

def member_tabicl(D, fold, deadline, order):
    import types
    from tabicl import TabICLClassifier
    path = TABICL_CKPT

    def cached_load(self):
        if 'm' not in _TABICL:
            ck = torch.load(path, map_location='cpu', weights_only=True)
            from tabicl._model.tabicl import TabICL
            model = TabICL(**ck['config'])
            model.load_state_dict(ck['state_dict'])
            model.eval()
            _TABICL['m'], _TABICL['cfg'] = (model, ck['config'])
        self.model_path_, self.model_, self.model_config_ = (path, _TABICL['m'], _TABICL['cfg'])
    V, H = (D.visible, D.hidden)
    G = D.gcodes

    def encode(ctx_rows, *others):
        p = G.shape[1]
        outs = []
        rank = []
        for c in range(p):
            cnt = np.bincount(G[ctx_rows, c], minlength=D.gcard[c])
            r = np.empty(D.gcard[c], np.float32)
            r[np.argsort(-cnt, kind='stable')] = np.arange(D.gcard[c])
            rank.append(r)
        for rows in (ctx_rows,) + others:
            o = np.empty((len(rows), 2 * p), np.float32)
            for c in range(p):
                o[:, c] = rank[c][G[rows, c]]
                o[:, p + c] = G[rows, c]
            outs.append(o)
        return outs
    blend_rows = np.where(fold == 0)[0]
    fit_rows = np.where(fold != 0)[0]
    Xf, Xb = encode(V[fit_rows], V[blend_rows])
    Xa, Xh = encode(V, H)
    ob = np.zeros((len(blend_rows), D.J, D.kmax), np.float32)
    oh = np.zeros((len(H), D.J, D.kmax), np.float32)
    done = np.zeros(D.J, bool)
    errors = 0

    def run(Xc, y, Xq, k):
        clf = TabICLClassifier(n_estimators=2, model_path=path, allow_auto_download=False, random_state=0, verbose=False)
        clf._load_model = types.MethodType(cached_load, clf)
        clf.fit(Xc, y)
        out = np.zeros((Xq.shape[0], k))
        out[:, np.asarray(clf.classes_, dtype=int)] = clf.predict_proba(Xq)
        return out
    for j in order:
        if time.time() > deadline:
            break
        k = D.ks[j]
        yv = D.Y[V, j]
        okf = yv[fit_rows] >= 0
        oka = yv >= 0
        if len(np.unique(yv[fit_rows][okf])) < 2:
            continue
        try:
            pb = run(Xf[okf], yv[fit_rows][okf], Xb, k)
            ph = run(Xa[oka], yv[oka], Xh, k)
            if np.isfinite(pb).all() and np.isfinite(ph).all():
                ob[:, j, :k] = 0.998 * pb + 0.002 / k
                oh[:, j, :k] = 0.998 * ph + 0.002 / k
                done[j] = True
        except Exception:
            errors += 1
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if errors >= 3 and (not done.any()):
                return None
    if not done.any():
        return None
    return (ob, oh, done, blend_rows)

def em_weights(P, prior=None, strength=0.0, iters=300):
    n, M = P.shape
    w = np.full(M, 1.0 / M) if prior is None else prior.copy()
    for _ in range(iters):
        mix = P @ w
        r = P * w / np.maximum(mix, 1e-300)[:, None]
        if prior is None or strength == 0:
            w_new = r.mean(0)
        else:
            w_new = (r.sum(0) + strength * prior) / (n + strength)
        if np.abs(w_new - w).max() < 1e-07:
            w = w_new
            break
        w = w_new
    return w

def true_probs(P3, y, ks):
    out = np.ones(y.shape, np.float64)
    for j, k in enumerate(ks):
        ok = y[:, j] >= 0
        p = floor_mix(P3[ok, j, :k].astype(np.float64))
        out[ok, j] = p[np.arange(ok.sum()), y[ok, j]]
    return out

def floor_correct(q):
    q = np.clip(np.asarray(q, float), 0, None)
    q = q / np.maximum(q.sum(1, keepdims=True), 1e-300)
    n, K = q.shape
    if K * FLOOR >= 1:
        return q
    srt = -np.sort(-q, axis=1)
    cs = np.cumsum(srt, 1)
    m = np.arange(1, K + 1)[None, :]
    c = (1 - (K - m) * FLOOR) / np.maximum(cs, 1e-300)
    valid = c * srt >= FLOOR - 1e-15
    mstar = valid.sum(1)
    mstar = np.maximum(mstar, 1)
    cst = c[np.arange(n), mstar - 1]
    r = np.maximum(cst[:, None] * q, FLOOR)
    r = r / r.sum(1, keepdims=True)
    p = (r - FLOOR) / (1 - K * FLOOR)
    p = np.clip(p, 0, None)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-300)

def budget_for(D, schema):
    n_rows = int(schema.get('dataset', {}).get('n_rows', len(D.visible) + len(D.hidden)))
    split = schema.get('split', {})
    phase2 = len(D.hidden) == split.get('n_test', -1) or len(D.hidden) > split.get('n_dev', 10 ** 9)
    total = (3600.0 if phase2 else 900.0) * CLOCK_SCALE
    target = total * 0.86 - 40.0
    remaining = target - (time.time() - T_IMPORT)
    this = KNOWN_COST.get(n_rows, D.J * (len(D.visible) + len(D.hidden)))
    pending = sum((c for r, c in KNOWN_COST.items() if r != n_rows and r not in CLOCK['done']))
    share = this / (this + pending) if this + pending > 0 else 1.0
    return (max(30.0, remaining * share), phase2, n_rows)

def run(frame, schema):
    t0 = time.time()
    D = Data(frame, schema)
    budget, phase2, n_rows = budget_for(D, schema)
    deadline = t0 + budget
    V, H, J, ks, kmax = (D.visible, D.hidden, D.J, D.ks, D.kmax)
    log('instrument rows=%d visible=%d hidden=%d J=%d budget=%.0fs phase2=%s' % (n_rows, len(V), len(H), J, budget, phase2))
    rng = np.random.RandomState(SEED)
    fold = rng.permutation(len(V)) % N_FOLDS
    yv = D.Y[V]
    oof, hid = ({}, {})
    mo = np.zeros((len(V), J, kmax), np.float32)
    for f in range(N_FOLDS):
        tr, va = (np.where(fold != f)[0], np.where(fold == f)[0])
        for j, k in enumerate(ks):
            mo[va, j, :k] = marginal(yv[tr, j], k)
    mh = np.zeros((len(H), J, kmax), np.float32)
    for j, k in enumerate(ks):
        mh[:, j, :k] = marginal(yv[:, j], k)
    oof['marg'], hid['marg'] = (mo, mh)

    def frac(x):
        return t0 + budget * x
    discr = MODE in ('v3', 'hybrid')
    bayes = MODE in ('bayes', 'hybrid')
    if MODE == 'hybrid':
        F = dict(backoff=0.05, lr=0.12, mlp=0.32, knn=0.42, gbdt=0.56, backoff_eb=0.6, aode=0.66, dpmpm=0.71, irt=0.79, tabicl=0.94)
    elif MODE == 'bayes':
        F = dict(backoff_eb=0.12, aode=0.3, dpmpm=0.45, irt=0.62, tabicl=0.93)
    else:
        F = dict(backoff=0.12, lr=0.22, mlp=0.45, knn=0.58, gbdt=0.76, tabicl=0.93)
    skip = set(filter(None, os.environ.get('SB_SKIP', '').split(',')))

    def try_member(name, fn, *args):
        if name in skip:
            return None
        try:
            r = fn(*args)
            log(name, 'done' if r is not None else 'dropped')
            return r
        except Exception as e:
            log(name, 'failed', repr(e))
            return None
    if discr:
        r = try_member('backoff', member_backoff, D, fold, frac(F['backoff']))
        if r is not None:
            oof['backoff'], hid['backoff'] = r
        if _TORCH and D.given:
            for cfg in NN_CONFIGS:
                r = try_member(cfg['name'], member_nn, D, fold, cfg, frac(F[cfg['name']]))
                if r is not None:
                    oof[cfg['name']], hid[cfg['name']] = r
            base = 'mlp' if 'mlp' in oof else 'lr' if 'lr' in oof else 'marg'
            r = try_member('knn', member_knn, D, oof[base], hid[base], frac(F['knn']))
            if r is not None:
                oof['knn'], hid['knn'] = r
    gb_done = None
    if discr and D.given:
        r = try_member('gbdt', member_gbdt, D, fold, frac(F['gbdt']))
        if r is not None:
            oof['gbdt'], hid['gbdt'], gb_done = r
    if bayes and D.given:
        for name, fn in (('backoff_eb', member_backoff_eb), ('aode', member_aode), ('dpmpm', member_dpmpm), ('irt', member_irt)):
            if name in ('dpmpm', 'irt') and (not _TORCH):
                continue
            r = try_member(name, fn, D, fold, frac(F[name]))
            if r is not None:
                oof[name], hid[name] = r
    names = list(oof)
    PT = {m: true_probs(oof[m], yv, ks) for m in names}
    if gb_done is not None and 'gbdt' in PT:
        PT['gbdt'][:, ~gb_done] = PT['marg'][:, ~gb_done]
    allP = np.concatenate([np.stack([PT[m][:, j][yv[:, j] >= 0] for m in names], 1) for j in range(J)], 0)
    if allP.shape[0] > 300000:
        allP = allP[np.random.RandomState(SEED).choice(allP.shape[0], 300000, replace=False)]
    w_glob = em_weights(allP)
    W = np.zeros((J, len(names)))
    for j in range(J):
        ok = yv[:, j] >= 0
        if ok.sum() < 5:
            W[j] = np.eye(len(names))[0]
            continue
        P = np.stack([PT[m][ok, j] for m in names], 1)
        w = em_weights(P, prior=w_glob, strength=30.0)
        if gb_done is not None and 'gbdt' in names and (not gb_done[j]):
            w[names.index('gbdt')] = 0.0
            w = w / w.sum()
        W[j] = w
    log('stage-1 mean weights', dict(zip(names, np.round(W.mean(0), 3))))
    out_v = np.zeros((len(V), J, kmax), np.float64)
    out_h = np.zeros((len(H), J, kmax), np.float64)
    for mi, m in enumerate(names):
        out_v += W[:, mi][None, :, None] * oof[m]
        out_h += W[:, mi][None, :, None] * hid[m]
    del oof
    if _TORCH and D.given and (DEVICE is not None) and (DEVICE.type == 'cuda') and os.path.exists(TABICL_CKPT) and (os.environ.get('SB_TABICL', '1') == '1'):
        try:
            ent = [-(marginal(yv[:, j], k) * np.log(marginal(yv[:, j], k))).sum() for j, k in enumerate(ks)]
            order = list(np.argsort(ent)[::-1])
            r = member_tabicl(D, fold, frac(F['tabicl']), order)
            if r is not None:
                tb, th, tdone, brows = r
                P1 = true_probs(out_v[brows].astype(np.float32), yv[brows], ks)
                P2 = true_probs(tb, yv[brows], ks)
                pairs = []
                for j in np.where(tdone)[0]:
                    ok = yv[brows, j] >= 0
                    pairs.append(np.stack([P1[ok, j], P2[ok, j]], 1))
                wg = em_weights(np.concatenate(pairs, 0)) if pairs else np.array([1.0, 0.0])
                wt = []
                for j in np.where(tdone)[0]:
                    ok = yv[brows, j] >= 0
                    w = em_weights(np.stack([P1[ok, j], P2[ok, j]], 1), prior=wg, strength=40.0)
                    out_h[:, j] = w[0] * out_h[:, j] + w[1] * th[:, j]
                    out_v[brows, j] = w[0] * out_v[brows, j] + w[1] * tb[:, j]
                    wt.append(w[1])
                log('tabicl on %d/%d items, mean weight %.3f' % (int(tdone.sum()), J, float(np.mean(wt)) if wt else 0))
        except Exception as e:
            log('tabicl failed', repr(e))
    temps = (0.8, 0.9, 1.0, 1.1, 1.25)
    for j, k in enumerate(ks):
        ok = yv[:, j] >= 0
        if ok.sum() < 50:
            continue
        pv = np.clip(out_v[ok, j, :k], 1e-12, None)
        best_t, best_l = (1.0, None)
        for t in temps:
            q = pv ** t
            q = floor_mix(q / q.sum(1, keepdims=True))
            l = np.log(q[np.arange(ok.sum()), yv[ok, j]]).mean()
            if best_l is None or l > best_l + (1e-05 if t != 1.0 else 0):
                best_t, best_l = (t, l)
        if best_t != 1.0:
            ph = np.clip(out_h[:, j, :k], 1e-12, None) ** best_t
            out_h[:, j, :k] = ph / ph.sum(1, keepdims=True)
    for j, (c, open_codes) in D.given_gate.items():
        k = ks[j]
        na = k - 1
        y = yv[:, j]
        ok = y >= 0
        is_open = np.isin(D.gcodes[V, c], open_codes)
        n_open = int((ok & is_open).sum())
        n_closed = int((ok & ~is_open).sum())
        if n_open < 20 or n_closed < 20:
            continue
        if (y[ok & is_open] == na).any() or (y[ok & ~is_open] != na).any():
            continue
        h_open = np.isin(D.gcodes[H, c], open_codes)
        p = out_h[:, j, :k]
        rest = p[:, :na] / np.maximum(p[:, :na].sum(1, keepdims=True), 1e-300)
        e_open, e_closed = (1.0 / (n_open + 2), 1.0 / (n_closed + 2))
        p_na = np.where(h_open, e_open, 1 - e_closed)
        p_na = np.where(h_open, np.minimum(p_na, p[:, na]), np.maximum(p_na, p[:, na]))
        out_h[:, j, :na] = rest * (1 - p_na)[:, None]
        out_h[:, j, na] = p_na
    pos = {r: i for i, r in enumerate(H)}
    final = {}
    for j, k in enumerate(ks):
        p = np.nan_to_num(out_h[:, j, :k].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        p = np.maximum(p, 0)
        bad = p.sum(1) <= 0
        if bad.any():
            p[bad] = mh[bad, j, :k]
        if os.environ.get('SB_FLOORFIX', '1') == '1':
            p = floor_correct(p)
        final[j] = p
    vectors = []
    for r in range(len(frame)):
        if not D.blank[r].any():
            continue
        hr = pos[r]
        for j in range(J):
            if D.blank[r, j]:
                v = final[j][hr]
                if not np.isfinite(v).all() or v.sum() <= 0:
                    v = mh[hr, j, :ks[j]]
                vectors.append(v.tolist())
    CLOCK['done'].add(n_rows)
    log('instrument done in %.1fs' % (time.time() - t0))
    return vectors

def fallback(frame, schema):
    items = [n for n, r in schema['items'].items() if r['class'] in ('GIVEN', 'PREDICT') and n in frame.columns]
    targets = [n for n in items if schema['items'][n]['class'] == 'PREDICT']
    marg = {}
    for t in targets:
        opts = options_for(schema, t)
        counts = frame[t].map(lambda v: None if _isna(v) else str(v)).value_counts()
        w = np.array([counts.get(o, 0) + 0.5 for o in opts], float)
        marg[t] = (w / w.sum()).tolist()
    values = frame[targets].to_numpy(dtype=object)
    return [marg[targets[c]] for r in range(values.shape[0]) for c in range(len(targets)) if _isna(values[r, c])]

def predict(frame, schema):
    try:
        return run(frame, schema)
    except Exception:
        if VERBOSE:
            import traceback
            traceback.print_exc()
        return fallback(frame, schema)
