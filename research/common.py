"""Shared research utilities for the BSE Quant Track (multi-day research). Decision after close u, execution at open u+1."""
import os
import numpy as np, pandas as pd
from statistics import NormalDist

DATA = os.environ.get('BSE_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))   # folder with Asset_A..G.csv (not committed)
A6 = [f"Asset_{c}" for c in "ABCDEF"]            # Asset_G duplicates Asset_B and is excluded


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True))


def load(folder=DATA):
    P = {k: {} for k in "OHLCV"}
    for a in A6:
        df = pd.read_csv(f"{folder}/{a}.csv", parse_dates=["Date"]).set_index("Date").sort_index()
        df = df.rename(columns={"Close/Last": "Close"})
        for k, col in zip("OHLCV", ["Open", "High", "Low", "Close", "Volume"]):
            P[k][a] = _num(df[col])
    P = {k: pd.DataFrame(v) for k, v in P.items()}
    idx = P["O"].dropna().index
    for k in P:
        idx = idx.intersection(P[k].dropna().index)
    return {k: v.loc[idx] for k, v in P.items()}


def cz(x):
    """Cross-sectional z-score per day."""
    sd = x.std(axis=1, ddof=0).replace(0, np.nan)
    return x.sub(x.mean(axis=1), axis=0).div(sd, axis=0)


class Data:
    def __init__(self):
        P = load()
        self.O, self.H, self.L, self.C, self.V = (P[k] for k in "OHLCV")
        self.n = len(self.C); self.split = int(self.n * 5 / 7)
        self.ret = self.C.pct_change()
        self.vol20, self.vol60 = self.ret.rolling(20).std(), self.ret.rolling(60).std()

    def tsm(self, L):
        return np.tanh((self.C / self.C.shift(L) - 1) / (self.vol60 * np.sqrt(L)))

    def trend_signed(self, Ls=(63, 126, 252)):
        return sum(self.tsm(L) for L in Ls) / len(Ls)

    def fwd(self, h):
        """h-day open-to-open return for a decision at close u (enter open u+1, exit open u+1+h)."""
        return self.O.shift(-(h + 1)) / self.O.shift(-1) - 1

    def features(self):
        C, O, H, L, V, ret = self.C, self.O, self.H, self.L, self.V, self.ret
        mkt = ret.mean(axis=1)                                   # ~ first principal component
        beta = ret.rolling(60).cov(mkt).div(mkt.rolling(60).var(), axis=0)
        resid = ret - beta.mul(mkt, axis=0)
        rng = (H - L) / C
        F = {
            "trend":     self.trend_signed().fillna(0.0),        # time-series trend (not demeaned)
            "rev1":      cz(-ret),
            "gapfade":   cz(-(O / C.shift(1) - 1) / self.vol20),
            "o2c_rev":   cz(-(C / O - 1) / self.vol20),
            "rev5":      cz(-(C / C.shift(5) - 1)),
            "close_pos": cz((C - L) / (H - L) - 0.5),
            "range_exp": cz(rng / rng.rolling(20).mean() - 1),
            "vol_spike": cz(np.log(V / V.rolling(20).mean()) * np.sign(ret)),
            "res_rev5":  cz(-resid.rolling(5).sum()),
            "res_mom":   cz(resid.rolling(126).sum()),
        }
        return F


# ---------------------------------------------------------------- sizing / execution
def tgt_matrix(S, D, vs=None, cl=20, tv=0.10, cap=1.0, start=300, every=1):
    """Row u = target weights decided after close u (executed at open u+1). Inverse-vol sizing, vol target, gross cap.
    every > 1: targets are only refreshed every `every` days (scheduled rebalance); in between the last target is kept."""
    vs = D.vol20 if vs is None else vs
    Sv, Vv, Rv = S.values, vs.values, D.ret.values
    T = np.zeros(Sv.shape)
    for u in range(start - 1, D.n - 1):
        if every > 1 and (u - (start - 1)) % every != 0:
            T[u] = T[u - 1]; continue
        s, v = Sv[u], Vv[u]
        if not (np.isfinite(s).all() and np.isfinite(v).all()) or np.abs(s).sum() == 0:
            continue
        raw = s / v
        cov = np.cov(Rv[u - cl + 1:u + 1].T) * 252
        pv = np.sqrt(max(raw @ cov @ raw, 1e-12))
        t = raw * tv / pv
        g = np.abs(t).sum()
        T[u] = t * cap / g if g > cap else t
    return T


def execute(T, D, start=300, band=0.05, max_hold=20, cost=5e-4, cap=1.0, cooldown=1):
    """cooldown = number of consecutive flat days after a forced hold-cap exit (1 = flat only on the exit day)."""
    n, k = T.shape; Ov, Cv = D.O.values, D.C.values
    cur, age, block, rows = np.zeros(k), np.zeros(k, int), np.zeros(k, int), []
    for t in range(start, n):
        tgt, new = T[t - 1], cur.copy()
        for i in range(k):
            if block[i] > 0:
                new[i] = 0.0; block[i] -= 1; continue
            if tgt[i] == 0 and cur[i] != 0: new[i] = 0.0
            elif abs(tgt[i] - cur[i]) > band or (np.sign(tgt[i]) != np.sign(cur[i]) and tgt[i] != 0): new[i] = tgt[i]
            if age[i] >= max_hold: new[i] = 0.0; block[i] = cooldown - 1
        g = np.abs(new).sum()
        if g > cap: new *= cap / g
        px1 = Ov[t + 1] if t + 1 < n else Cv[t]
        r = float(new @ (px1 / Ov[t] - 1)); c = cost * np.abs(new - cur).sum()
        rows.append((r - c, np.abs(new).sum(), c))
        age = np.where((new != 0) & (np.sign(new) == np.sign(cur)), age + 1, np.where(new != 0, 1, 0)); cur = new
    return pd.DataFrame(rows, columns=["net", "gross", "cost"], index=D.C.index[start:n])


# ---------------------------------------------------------------- metrics
def met(r):
    eq = (1 + r).cumprod()
    return r.mean() / r.std() * np.sqrt(252), eq.iloc[-1] ** (252 / len(r)) - 1, (eq / eq.cummax() - 1).min()


def summarize(d, D, W=756):
    r = d.net; tr, va = r[r.index < D.C.index[D.split]], r[r.index >= D.C.index[D.split]]
    ms = []
    for i in range(0, len(r) - W + 1, 21):
        x = r.iloc[i:i + W]; eq = (1 + x).cumprod()
        ms.append((x.mean() / x.std() * np.sqrt(252), eq.iloc[-1] ** (252 / W) - 1, (eq / eq.cummax() - 1).min()))
    ms = np.array(ms); yr = lambda y: float((1 + r[r.index.year == y]).prod() - 1)
    return dict(tr_sh=met(tr)[0], va_sh=met(va)[0], full_sh=met(r)[0], full_total=float((1 + r).prod() - 1),
                roll_sh_min=ms[:, 0].min(), roll_sh_med=np.median(ms[:, 0]), roll_cagr_med=np.median(ms[:, 1]),
                roll_dd_worst=ms[:, 2].min(), ret_2020=yr(2020), ret_2022=yr(2022), gross=d.gross.mean(),
                cost_bps=d.cost.mean() * 252 * 1e4)


def deflated_sharpe(r, n_trials, sr_var_daily):
    """Bailey & Lopez de Prado deflated Sharpe: probability the true Sharpe > 0 after n_trials selection."""
    nd = NormalDist(); g = 0.5772156649
    sr, T = r.mean() / r.std(), len(r)
    sr0 = np.sqrt(sr_var_daily) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * np.e)))
    sk, ku = r.skew(), r.kurt() + 3
    return nd.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))


def ridge_walk(F, Y, cols, start=300, refit=21, h=10, alpha=1000.0, train_start=130):
    """Pooled (asset-blind) ridge, refit every `refit` days on rows whose h-day targets were fully realised before the decision."""
    n, k = Y.shape; Xs = np.stack([F[c].values for c in cols], axis=-1)
    P = np.full((n, k), np.nan); coefs = None
    for r in range(start - 1, n, refit):
        last = r - 1 - h                                           # target of row v ends at open v+1+h <= r
        X = Xs[train_start:last + 1].reshape(-1, len(cols)); y = Y.values[train_start:last + 1].reshape(-1)
        m = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if m.sum() < 500: continue
        coefs = np.linalg.solve(X[m].T @ X[m] + alpha * np.eye(len(cols)), X[m].T @ y[m])
        blk = Xs[r:r + refit]; P[r:r + refit] = np.where(np.isfinite(blk).all(axis=2), blk @ coefs, np.nan)
    return P, coefs
