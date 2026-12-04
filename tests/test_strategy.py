"""Tests for strategy.py. They use synthetic prices, so they run without the competition data.
Run from the repo root:  python -m pytest -q
"""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import strategy as S


def synthetic(n=450, drift=0.0015, vol=0.01, seed=0):
    """Six trending assets plus Asset_G as an exact copy of Asset_B (as in the real data)."""
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(drift, vol, size=(n, 6)), axis=0))
    df = pd.DataFrame(px, columns=S.TRADED, index=pd.bdate_range("2020-01-01", periods=n))
    df["Asset_G"] = df["Asset_B"]
    return df[S.ASSETS]


def day(closes, i, open_scale=1.0):
    return {a: {"Open": closes.iloc[i][a] * open_scale, "Close": closes.iloc[i][a]} for a in S.ASSETS}


def run(closes, start=300, params=None):
    st = S.Strategy(params)
    st.warm_start(closes.iloc[:start])
    out = []
    for i in range(start, len(closes)):
        w = st.on_day_close(day(closes, i), None)          # exactly one call per day
        out.append(np.array([w[a] for a in S.ASSETS]))
    return st, np.vstack(out)


def test_output_has_all_seven_assets_as_floats():
    st = S.Strategy(); w = st.on_day_close(day(synthetic(), 0), None)
    assert list(w) == S.ASSETS and all(isinstance(v, float) for v in w.values())


def test_zero_weights_until_enough_history():
    c = synthetic(); st = S.Strategy()
    for i in range(250):                                   # fewer than 253 closes
        assert all(v == 0 for v in st.on_day_close(day(c, i), None).values())


def test_constraints_long_only_gross_cap_and_asset_g_unused():
    _, W = run(synthetic())
    assert W.min() >= 0 and np.abs(W).sum(axis=1).max() <= 1 + 1e-9
    assert np.abs(W[:, 6]).max() == 0 and np.isfinite(W).all()
    assert (W.sum(axis=1) > 0).any(), "synthetic uptrend should produce some positions"


@pytest.mark.parametrize("cooldown", [1, 5])
def test_hold_cap_and_reentry_gap(cooldown):
    _, W = run(synthetic(n=600), params=dict(S.PARAMS, cooldown=cooldown))
    for j in range(6):
        col, i, n = W[:, j], 0, len(W)
        while i < n:
            if col[i] != 0:
                k = i
                while k < n and col[k] != 0: k += 1
                assert k - i <= 20, "position held longer than the cap"
                if k - i == 20 and k < n:                  # forced close: must stay flat for `cooldown` days
                    gap = 0
                    while k + gap < n and col[k + gap] == 0: gap += 1
                    assert gap >= cooldown or k + gap == n
                i = k
            else:
                i += 1


def test_open_prices_do_not_affect_weights():
    c = synthetic(); a, b = S.Strategy(), S.Strategy()
    a.warm_start(c.iloc[:300]); b.warm_start(c.iloc[:300])
    for i in range(300, 380):
        wa = a.on_day_close(day(c, i, 1.0), None); wb = b.on_day_close(day(c, i, 1.07), None)
        assert wa == wb


def test_online_feed_equals_warm_start_then_continue():
    # Before 253 closes exist the strategy cannot hold anything, so feeding days one by one and
    # loading them with warm_start must leave identical state.
    c = synthetic(); a = S.Strategy(); b = S.Strategy(); b.warm_start(c.iloc[:200])
    for i in range(200): a.on_day_close(day(c, i), None)
    for i in range(200, 380):
        assert a.on_day_close(day(c, i), None) == b.on_day_close(day(c, i), None)


def test_reset_restores_a_fresh_strategy():
    c = synthetic(); st = S.Strategy(); st.warm_start(c.iloc[:300])
    for i in range(300, 330): st.on_day_close(day(c, i), None)
    st.reset(); fresh = S.Strategy()
    assert st.on_day_close(day(c, 0), None) == fresh.on_day_close(day(c, 0), None)


def test_input_formats_give_the_same_result():
    c = synthetic(); plain = S.Strategy(); alt = S.Strategy()
    plain.warm_start(c.iloc[:300]); alt.warm_start(c.iloc[:300])
    row = c.iloc[300]
    w_plain = plain.on_day_close({a: {"Open": row[a], "Close": row[a]} for a in S.ASSETS}, None)
    w_str = alt.on_day_close({a: {"Close/Last": f"${row[a]:,.4f}"} for a in S.ASSETS}, None)   # "$" strings, Close/Last key
    assert w_plain.keys() == w_str.keys()
    assert all(abs(w_plain[a] - w_str[a]) < 1e-3 for a in S.ASSETS)
    df = pd.DataFrame({a: {"Open": row[a], "Close": row[a]} for a in S.ASSETS})                # assets as columns
    third = S.Strategy(); third.warm_start(c.iloc[:300])
    assert third.on_day_close(df, None) == w_plain


def test_missing_close_is_forward_filled_not_a_crash():
    c = synthetic(); st = S.Strategy(); st.warm_start(c.iloc[:300])
    d = day(c, 300); d["Asset_A"] = {"Open": np.nan, "Close": np.nan}
    w = st.on_day_close(d, None)
    assert all(np.isfinite(v) for v in w.values())


def test_holdings_report_matches_the_last_weights():
    c = synthetic(); st, W = run(c)
    h = st.holdings()
    assert all(abs(h[a]["weight"] - W[-1][S.ASSETS.index(a)]) < 1e-12 for a in S.TRADED)
    assert all(v["days_held"] <= 20 for v in h.values())
    assert sum(abs(v["weight"]) for v in h.values()) <= 1 + 1e-9


def test_deterministic():
    c = synthetic(); _, W1 = run(c); _, W2 = run(c)
    assert np.array_equal(W1, W2)
