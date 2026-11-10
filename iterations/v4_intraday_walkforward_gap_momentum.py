"""
BSE Quant Track -- open-to-close daily strategy.

Blend of cross-sectional short-term reversal + cross-sectional medium-term
momentum, volatility-scaled, portfolio-vol-targeted, with a drawdown throttle.

Interface (provisional per the competition brief):
    on_day_close(daily_data, portfolio_state) -> {"Asset_A": w, ..., "Asset_G": w}

IMPORTANT: nothing here has been tuned or validated on the competition data.
All parameters are a-priori defaults. Run `python strategy.py <data_dir>` to
get a train/validation split report on your own CSVs before trusting anything.
"""
import sys
import numpy as np
import pandas as pd

ASSETS = [f"Asset_{c}" for c in "ABCDEFG"]
COST_PER_SIDE = 0.0005  # 5 bps entry + 5 bps exit, charged on notional

# --- Parameters: round numbers chosen from standard conventions, NOT fitted. ---
# Few parameters + round values = fewer degrees of freedom to overfit.
PARAMS = dict(
    rev_lb=5,            # short-term reversal lookback (trading days)
    mom_lb=120,          # momentum window (~6 months)
    mom_skip=5,          # skip most recent week (avoids overlap w/ reversal)
    vol_lb=20,           # per-asset open->close vol window
    cov_lb=60,           # covariance window for portfolio vol targeting
    deadband=0.5,        # |cross-sectional z| below this => no position (cost hurdle)
    target_daily_vol=0.008,  # ~12.7% annualised portfolio vol target
    max_gross=1.0,
    dd_start=0.05,       # begin de-risking at 5% drawdown
    dd_floor_at=0.20,    # reach min_scale at 20% drawdown
    min_scale=0.25,
    model=True,          # True: walk-forward linear model; False: original blend
    hurdle_bps=10.0,     # trade a name only if |predicted return| > round-trip cost
    gross=0.5,           # gross exposure on active days (before drawdown throttle)
    fit_start=130,       # first row used to fit the linear model
    rev_w=0.5,           # weight on reversal z-score (momentum gets 1 - rev_w)
    top_k=None,          # if set, keep only the k highest-|score| names
    dup_of={"Asset_G": "Asset_B"},  # series with ~1.00 open->close correlation
)


# ----------------------------------------------------------------------------
# Signal generation (pure functions of data up to T-1 close)
# ----------------------------------------------------------------------------
def _xz(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score; zero if the cross-section is degenerate."""
    s = s - s.mean()
    sd = s.std(ddof=0)
    return s / sd if sd > 1e-12 else s * 0.0


def compute_weights(opens: pd.DataFrame, closes: pd.DataFrame,
                    drawdown: float = 0.0, p: dict = PARAMS) -> pd.Series:
    """
    opens/closes: rows = completed trading days (oldest..T-1), cols = assets.
    Returns signed weights for day T. Used identically by live and backtest,
    so there is no research/production mismatch.

    Duplicate assets (p["dup_of"], i.e. Asset_G is the same stock as Asset_B)
    are excluded entirely: signals, volatility and covariance use 6 assets,
    and Asset_G always gets a zero weight. The output still has 7 entries.
    """
    core = _model_core if p.get("model") else _core
    dup = {d: k for d, k in (p.get("dup_of") or {}).items() if d in closes.columns}
    if not dup:
        return core(opens, closes, drawdown, p)
    keep = [a for a in closes.columns if a not in dup]
    wu = core(opens[keep], closes[keep], drawdown, p)
    w = pd.Series(0.0, index=closes.columns)
    w[keep] = wu
    # Duplicates keep a zero weight; the representative carries the full position.
    return w


def _model_core(opens, closes, drawdown, p):
    """
    Walk-forward linear model of next-day open->close return (vol-normalised)
    on two cross-sectional z-scored features, refit on all completed days:
      * mom : C[t-5]/C[t-125]-1            (medium-term momentum, +)
      * gap : (O[t]/C[t-1]-1) / vol        (last overnight gap tends to fade
                                            intraday the next day, -)
    A name trades only if |predicted return| exceeds `hurdle_bps` (the 10 bps
    round-trip cost): this is the cost control. Every feature at row u uses
    data through day u; every training target is a completed day, so nothing
    from day T leaks into day T's weights.
    """
    n = len(closes)
    w = pd.Series(0.0, index=closes.columns)
    fs = p["fit_start"]
    if n < fs + 60:
        return w
    c = closes.ffill()
    o2c = (closes / opens - 1.0).replace([np.inf, -np.inf], np.nan)
    vol = o2c.rolling(20).std()

    def cz(x):
        sd = x.std(axis=1, ddof=0).replace(0, np.nan)
        return x.sub(x.mean(axis=1), axis=0).div(sd, axis=0)

    X0 = cz(c.shift(5) / c.shift(125) - 1.0).values
    X1 = cz((opens / c.shift(1) - 1.0) / vol).values
    Y = (o2c / vol.shift(1)).values                      # target for row u
    Xtr = np.stack([X0[fs - 1:n - 1], X1[fs - 1:n - 1]], axis=-1).reshape(-1, 2)
    Ytr = Y[fs:n].reshape(-1)
    m = np.isfinite(Ytr) & np.isfinite(Xtr).all(axis=1)
    if m.sum() < 200:
        return w
    beta = np.linalg.lstsq(Xtr[m], Ytr[m], rcond=None)[0]

    vlast = vol.values[-1]
    x = np.column_stack([X0[-1], X1[-1]])
    pred = (x @ beta) * vlast                            # expected return
    ok = np.isfinite(pred) & np.isfinite(vlast) & (vlast > 0) \
        & (np.abs(pred) > p["hurdle_bps"] * 1e-4)
    if not ok.any():
        return w
    raw = np.where(ok, pred / vlast, 0.0)
    wv = raw / np.abs(raw).sum() * p["gross"]

    span = max(p["dd_floor_at"] - p["dd_start"], 1e-9)
    frac = np.clip((drawdown - p["dd_start"]) / span, 0.0, 1.0)
    wv = wv * (1.0 - (1.0 - p["min_scale"]) * frac)
    g = np.abs(wv).sum()
    if g > p["max_gross"]:
        wv = wv * (p["max_gross"] / g)
    return pd.Series(wv, index=closes.columns)


def _core(opens, closes, drawdown, p):
    w = pd.Series(0.0, index=closes.columns)
    if len(closes) < p["mom_lb"] + p["mom_skip"] + 2:
        return w  # warm-up: stay flat

    c = closes.ffill()
    last = c.iloc[-1]

    # 1) Short-term reversal: recent losers tend to bounce, winners to fade.
    #    Economic story: liquidity-provision / overreaction premium.
    rev = -(last / c.iloc[-1 - p["rev_lb"]] - 1.0)

    # 2) Medium-term momentum (skip the latest week).
    #    Economic story: gradual information diffusion / herding.
    ref = c.iloc[-1 - p["mom_skip"]]
    mom = ref / c.iloc[-1 - p["mom_skip"] - p["mom_lb"]] - 1.0

    # Blend of two cross-sectional z-scores with a single mixing weight.
    score = (p["rev_w"] * _xz(rev.fillna(0.0))
             + (1.0 - p["rev_w"]) * _xz(mom.fillna(0.0)))

    # TRANSACTION COSTS: positions are opened/closed every day, so *every*
    # active position costs ~10 bps of notional per day no matter what the
    # previous allocation was. The deadband (and optional top-k) drop
    # low-conviction names whose expected edge is unlikely to clear that hurdle.
    score[score.abs() < p["deadband"]] = 0.0
    if p.get("top_k"):
        score[score.abs().rank(ascending=False, method="first") > p["top_k"]] = 0.0

    o2c = (closes / opens - 1.0).replace([np.inf, -np.inf], np.nan)
    vol = o2c.iloc[-p["vol_lb"]:].std().fillna(0.01).clip(lower=1e-4)

    raw = score / vol  # inverse-vol sizing
    gross = raw.abs().sum()
    if gross <= 0:
        return w
    w = raw / gross  # unit gross

    # Portfolio vol targeting (never levers above max_gross).
    cov = o2c.iloc[-p["cov_lb"]:].cov().fillna(0.0)
    pv = float(np.sqrt(max(w.values @ cov.values @ w.values, 0.0)))
    scale = p["max_gross"] if pv <= 1e-9 else min(p["max_gross"], p["target_daily_vol"] / pv)

    # Drawdown throttle driven by evaluator-reported equity.
    span = max(p["dd_floor_at"] - p["dd_start"], 1e-9)
    frac = np.clip((drawdown - p["dd_start"]) / span, 0.0, 1.0)
    dd_scale = 1.0 - (1.0 - p["min_scale"]) * frac

    w = w * scale * dd_scale

    # Hard safety: enforce gross <= 1 and finiteness.
    w = w.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    g = w.abs().sum()
    if g > p["max_gross"]:
        w = w * (p["max_gross"] / g)
    return w


# ----------------------------------------------------------------------------
# Evaluator-facing wrapper
# ----------------------------------------------------------------------------
def _extract(daily_data):
    """Parse one day's OHLCV for 7 assets -> (open, close) Series.
    Interface is provisional, so accept DataFrame (assets as index or columns)
    or dict-of-dicts. Adjust here if the final evaluator format differs."""
    if isinstance(daily_data, pd.DataFrame):
        df = daily_data if set(ASSETS) & set(daily_data.index) else daily_data.T
    else:
        df = pd.DataFrame(daily_data).T
    cols = {str(c).lower(): c for c in df.columns}
    o = df[cols["open"]].reindex(ASSETS).astype(float)
    c = df[cols["close"]].reindex(ASSETS).astype(float)
    return o, c


class Strategy:
    def __init__(self, params=None):
        self.p = dict(PARAMS if params is None else params)
        self._o, self._c = [], []

    def warm_start(self, opens: pd.DataFrame, closes: pd.DataFrame):
        """Optionally seed with the public development history."""
        for i in range(len(closes)):
            self._o.append(opens.iloc[i][ASSETS].astype(float))
            self._c.append(closes.iloc[i][ASSETS].astype(float))

    def on_day_close(self, daily_data, portfolio_state=None):
        o, c = _extract(daily_data)
        self._o.append(o)
        self._c.append(c)
        # The model refits on all history, so no truncation (a few thousand rows).

        dd = 0.0
        if portfolio_state:
            eq = portfolio_state.get("equity", portfolio_state.get("portfolio_equity"))
            pk = portfolio_state.get("peak_equity")
            if eq and pk and pk > 0:
                dd = max(0.0, 1.0 - float(eq) / float(pk))

        # Build from plain arrays so opens/closes share one positional index
        # (Series names differ: 'Open' vs 'Close' would misalign on division).
        opens = pd.DataFrame(np.vstack([x.values for x in self._o]), columns=ASSETS)
        closes = pd.DataFrame(np.vstack([x.values for x in self._c]), columns=ASSETS)
        w = compute_weights(opens, closes, dd, self.p)
        return {a: float(w.get(a, 0.0)) for a in ASSETS}


_strategy = Strategy()


def on_day_close(daily_data, portfolio_state=None):
    return _strategy.on_day_close(daily_data, portfolio_state)


# ----------------------------------------------------------------------------
# Research harness (not part of the submission interface)
# ----------------------------------------------------------------------------
def load_dev(folder):
    o, c = {}, {}
    for a in ASSETS:
        df = pd.read_csv(f"{folder}/{a}.csv", parse_dates=["Date"]).set_index("Date").sort_index()
        df = df.rename(columns={"Close/Last": "Close"})  # Nasdaq-style export
        for col in ("Open", "Close"):  # strip "$" and thousands separators
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True))
        o[a], c[a] = df["Open"], df["Close"]
    return pd.DataFrame(o).dropna(), pd.DataFrame(c).dropna()


def backtest(O, C, start, end, p=PARAMS):
    """Walk-forward: weights for day t use only rows [:t] (i.e. through t-1)."""
    eq, peak, rets = 1.0, 1.0, []
    for t in range(start, end):
        dd = 1.0 - eq / peak
        w = compute_weights(O.iloc[:t], C.iloc[:t], dd, p)
        o2c = C.iloc[t] / O.iloc[t] - 1.0
        cost = (w.abs() * (COST_PER_SIDE + COST_PER_SIDE * C.iloc[t] / O.iloc[t])).sum()
        r = float((w * o2c).sum() - cost)
        eq *= 1 + r
        peak = max(peak, eq)
        rets.append(r)
    return pd.Series(rets, index=O.index[start:end])


def metrics(r: pd.Series):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return dict(
        sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0,
        cagr=eq.iloc[-1] ** (1 / yrs) - 1,
        max_dd=float((eq / eq.cummax() - 1).min()),
        active_days=int((r != 0).sum()),
    )


if __name__ == "__main__":
    O, C = load_dev(sys.argv[1] if len(sys.argv) > 1 else ".")
    split = int(len(C) * 5 / 7)  # first ~5y develop, last ~2y validate
    # Warm-up needs mom_lb+skip+2 rows, so train segment starts after that.
    warm = 300 if PARAMS.get("model") else PARAMS["mom_lb"] + PARAMS["mom_skip"] + 2
    print("TRAIN     ", metrics(backtest(O, C, warm, split)))
    print("VALIDATION", metrics(backtest(O, C, split, len(C))))
