"""
BSE Quant Track -- multi-day trend strategy (positions held up to ~1 month).

HYPOTHESIS
    Stocks trend: assets with sustained positive medium/long-term returns tend to keep
    earning a risk premium, and trend-following cuts exposure before/within large
    drawdowns. The strategy is LONG-ONLY per asset: hold an asset only while its
    trend is positive, size by inverse volatility, and scale the whole book to a
    volatility target. It is mostly equity beta with risk-timing, not stock-picking alpha.

SIGNAL (uses closing prices only, all completed days)
    score_i = max(0, mean_L tanh( (C_i / C_i[-L] - 1) / (vol_i * sqrt(L)) )), L in {63, 126, 252}
    vol_i   = std of the last 60 daily close-to-close returns (signal standardisation only)
    Averaging three lookbacks avoids betting on one tuned window.

SIZING / RISK
    raw_i  = score_i / vol20_i                     (inverse-vol, FAST 20-day window so risk
                                                    is cut quickly when volatility jumps)
    w      = raw * target_vol / portfolio_vol(raw) (20d covariance), target_vol = 10% annual
    gross capped at 1.0                            (competition limit)
    Asset_G is never traded: it is an exact duplicate of Asset_B in the development data.

COSTS AND HOLDING PERIOD
    * No-trade band: an existing position is only resized if its target moved by > 5% of
      equity (exits to zero and sign flips always execute). Costs are paid on turnover only.
    * Hold cap (organizer: positions must be closed within a month): a position (same-sign
      non-zero weight in an asset) is held at most `max_hold` = 20 consecutive trading days
      (~4 calendar weeks), then forced flat for `cooldown` trading days (default 1) before it
      may be re-opened.
    * Capital: the returned weights are the TOTAL target book (sum |w| <= 1), not new positions
      added to an existing book, so open positions never need more than 100% of equity.
    * Positions are tracked internally (weights, days held, days until forced close); read them
      with holdings(). The program never needs the evaluator to tell it what it holds.

TIMING (no look-ahead)
    on_day_close(day t data) uses only days <= t and returns the weights to be executed at
    the OPEN of day t+1 and held until the next call's open (open-to-open accounting).

NO FITTED PARAMETERS
    Every number above is a fixed constant in PARAMS; there is no model training or saved
    artifact, so results are reproducible from the code alone.

Interface (provisional, per the competition brief):
    on_day_close(daily_data, portfolio_state) -> {"Asset_A": w, ..., "Asset_G": w}
Optional helpers: warm_start(closes_df) to load history without trading, reset().
Dependencies: python 3, numpy, pandas.
"""
import sys
from collections import deque

import numpy as np
import pandas as pd

ASSETS = [f"Asset_{c}" for c in "ABCDEFG"]
TRADED = ["Asset_A", "Asset_B", "Asset_C", "Asset_D", "Asset_E", "Asset_F"]  # G == B
_IDX = [ASSETS.index(a) for a in TRADED]
COST_PER_SIDE = 0.0005  # 5 bps entry + 5 bps exit

PARAMS = dict(
    lookbacks=(63, 126, 252),
    vol_lb=60,         # volatility window used to standardise the trend signal
    size_vol_lb=20,    # faster window for inverse-vol sizing and the covariance estimate
    target_vol=0.10,   # annualised portfolio volatility target (the main risk dial)
    band=0.05,         # no-trade band (fraction of equity)
    max_hold=20,       # max consecutive trading days in one position
    cooldown=1,        # flat trading days after a forced exit before the asset may be re-opened (1 = exit day only)
    max_gross=1.0,
    history=300,       # rows of closes kept (needs >= max lookback + 1)
)


# ----------------------------------------------------------------------------
# Input parsing (the evaluator interface is provisional, so be liberal)
# ----------------------------------------------------------------------------
def _num(x):
    try:
        return float(str(x).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return np.nan


def _get_close(row):
    if row is None:
        return np.nan
    if np.isscalar(row):
        return _num(row)
    for k, v in row.items():
        if str(k).strip().lower() in ("close", "close/last", "adj close", "adj_close"):
            return _num(v)
    return np.nan


def _close_vector(daily_data):
    """One completed day -> array of 7 closes ordered as ASSETS (NaN if missing)."""
    if isinstance(daily_data, pd.DataFrame):
        df = daily_data if set(ASSETS) & set(map(str, daily_data.index)) else daily_data.T
        get = lambda a: df.loc[a] if a in df.index else None
    else:
        get = lambda a: daily_data.get(a)
    return np.array([_get_close(get(a)) for a in ASSETS], dtype=float)


def _previous_weights(state):
    """Previous allocations from portfolio_state, if the evaluator supplies them."""
    if not state:
        return None
    for key in ("previous_weights", "prev_weights", "previous_allocations",
                "allocations", "weights", "last_weights"):
        v = state.get(key) if hasattr(state, "get") else None
        if v is not None and hasattr(v, "get"):
            try:
                vec = np.array([float(v.get(a, 0.0) or 0.0) for a in TRADED])
            except (TypeError, ValueError):
                continue
            if np.isfinite(vec).all():
                return vec
    return None


# ----------------------------------------------------------------------------
# Strategy
# ----------------------------------------------------------------------------
class Strategy:
    def __init__(self, params=None):
        self.p = dict(PARAMS if params is None else params)
        self.reset()

    def reset(self):
        self._closes = deque(maxlen=self.p["history"])
        self._last = np.full(len(ASSETS), np.nan)
        self.cur = np.zeros(len(TRADED))
        self.age = np.zeros(len(TRADED), dtype=int)
        self.block = np.zeros(len(TRADED), dtype=int)   # remaining forced-flat days after a hold-cap exit

    def _push(self, row):
        row = np.where(np.isfinite(row), row, self._last)  # forward-fill gaps
        self._last = row
        self._closes.append(row.copy())

    def warm_start(self, closes):
        """Load completed history (DataFrame of closes, columns Asset_*) without trading."""
        for row in closes[ASSETS].astype(float).values:
            self._push(row)

    # -- signal + sizing: pure function of completed closes -------------------
    def _target(self):
        p, k = self.p, len(TRADED)
        C = np.array(self._closes)[:, _IDX]
        if len(C) < max(max(p["lookbacks"]) + 1, p["vol_lb"] + 1):
            return np.zeros(k)
        r = C[1:] / C[:-1] - 1.0
        vol_sig = r[-p["vol_lb"]:].std(axis=0, ddof=1)         # slow vol: standardises signal
        rs = r[-p["size_vol_lb"]:]                              # fast vol: sizing and risk
        vol = rs.std(axis=0, ddof=1)
        score = np.mean([np.tanh((C[-1] / C[-1 - L] - 1.0) / (vol_sig * np.sqrt(L)))
                         for L in p["lookbacks"]], axis=0)
        score = np.clip(score, 0.0, None)                      # long-only
        valid = np.isfinite(score) & np.isfinite(vol) & (vol > 0)
        raw = np.where(valid, score / np.where(valid, vol, 1.0), 0.0)
        if np.abs(raw).sum() == 0:
            return np.zeros(k)
        cov = np.nan_to_num(np.cov(rs.T) * 252.0)
        pv = np.sqrt(max(raw @ cov @ raw, 1e-12))
        tgt = raw * p["target_vol"] / pv
        g = np.abs(tgt).sum()
        if g > p["max_gross"]:
            tgt *= p["max_gross"] / g
        return tgt

    def on_day_close(self, daily_data, portfolio_state=None):
        p = self.p
        self._push(_close_vector(daily_data))
        prev = _previous_weights(portfolio_state)
        if prev is not None:                       # stay in sync with the evaluator
            self.cur = prev
            self.age[self.cur == 0] = 0
        tgt, cur, new = self._target(), self.cur, self.cur.copy()
        for i in range(len(TRADED)):
            if self.block[i] > 0:                                         # re-entry gap after a forced exit
                new[i] = 0.0
                self.block[i] -= 1
                continue
            if tgt[i] == 0 and cur[i] != 0:
                new[i] = 0.0                                              # exit always
            elif abs(tgt[i] - cur[i]) > p["band"] or \
                    (np.sign(tgt[i]) != np.sign(cur[i]) and tgt[i] != 0):
                new[i] = tgt[i]                                           # resize / enter
            if self.age[i] >= p["max_hold"]:
                new[i] = 0.0                                              # hold cap: close within ~a month
                self.block[i] = p["cooldown"] - 1
        new = np.nan_to_num(new, nan=0.0, posinf=0.0, neginf=0.0)
        g = np.abs(new).sum()
        if g > p["max_gross"]:
            new *= p["max_gross"] / g
        same = (new != 0) & (np.sign(new) == np.sign(cur))
        self.age = np.where(same, self.age + 1, np.where(new != 0, 1, 0))
        self.cur = new
        out = {a: 0.0 for a in ASSETS}
        out.update({a: float(w) for a, w in zip(TRADED, new)})
        return out

    def holdings(self):
        """Internally tracked book after the last call. Weights are TOTAL target holdings (fractions of equity,
        sum |w| <= 1), never increments, so the capital needed is always within equity.
        days_held = consecutive trading days the position has been open; days_left = days until the forced close."""
        mh = self.p["max_hold"]
        return {a: {"weight": float(w), "days_held": int(g), "days_left": (int(mh - g) if w != 0 else 0),
                    "flat_days_remaining": int(b)}
                for a, w, g, b in zip(TRADED, self.cur, self.age, self.block)}


_strategy = Strategy()


def on_day_close(daily_data, portfolio_state=None):
    return _strategy.on_day_close(daily_data, portfolio_state)


def warm_start(closes):
    _strategy.warm_start(closes)


def reset():
    _strategy.reset()


def holdings():
    return _strategy.holdings()


# ----------------------------------------------------------------------------
# Research harness (NOT part of the submission interface). It drives the public
# function day by day, so what is tested is exactly what is submitted.
# ----------------------------------------------------------------------------
def load_dev(folder):
    o, c = {}, {}
    for a in ASSETS:
        df = pd.read_csv(f"{folder}/{a}.csv", parse_dates=["Date"]).set_index("Date").sort_index()
        df = df.rename(columns={"Close/Last": "Close"})
        for col in ("Open", "Close"):
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True))
        o[a], c[a] = df["Open"], df["Close"]
    return pd.DataFrame(o).dropna(), pd.DataFrame(c).dropna()


def simulate(O, C, start=300, params=None, cost=COST_PER_SIDE):
    """Decide after close of day i, execute at open i+1, hold to open i+2 (last day: to close)."""
    strat = Strategy(params)
    strat.warm_start(C.iloc[:start - 1])
    n, prev, rows = len(C), np.zeros(len(ASSETS)), []
    for i in range(start - 1, n - 1):
        day = {a: {"Open": O.iloc[i][a], "Close": C.iloc[i][a]} for a in ASSETS}
        w = strat.on_day_close(day, None)
        wv = np.array([w[a] for a in ASSETS])
        t = i + 1
        px1 = O.iloc[t + 1].values if t + 1 < n else C.iloc[t].values
        r = float(wv @ (px1 / O.iloc[t].values - 1.0))
        c = cost * float(np.abs(wv - prev).sum())
        rows.append((O.index[t], r - c, c, np.abs(wv).sum(), wv))
        prev = wv
    df = pd.DataFrame({"net": [x[1] for x in rows], "cost": [x[2] for x in rows],
                       "gross": [x[3] for x in rows]}, index=[x[0] for x in rows])
    return df, np.vstack([x[4] for x in rows])


def metrics(r):
    eq = (1 + r).cumprod()
    return dict(sharpe=r.mean() / r.std() * np.sqrt(252), cagr=eq.iloc[-1] ** (252 / len(r)) - 1,
                max_dd=float((eq / eq.cummax() - 1).min()), total=float(eq.iloc[-1] - 1),
                active_days=int((r != 0).sum()))


if __name__ == "__main__":
    O, C = load_dev(sys.argv[1] if len(sys.argv) > 1 else ".")
    split = int(len(C) * 5 / 7)                    # ~first 5 years develop, last ~2 validate
    d, _ = simulate(O, C)
    ref = (O.shift(-1) / O - 1)[[a for a in TRADED]].mean(axis=1).reindex(d.index)
    for name, sl in (("TRAIN     ", d.index < C.index[split]), ("VALIDATION", d.index >= C.index[split])):
        m = {k: round(float(v), 3) for k, v in metrics(d.net[sl]).items()}
        b = {k: round(float(v), 3) for k, v in metrics(ref[sl].dropna()).items() if k in ("sharpe", "cagr", "max_dd")}
        print(name, m, "| avg gross", round(d.gross[sl].mean(), 2), "| cost bps/yr", round(d.cost[sl].mean() * 252 * 1e4))
        print("   reference equal-weight buy&hold (no costs):", b)
