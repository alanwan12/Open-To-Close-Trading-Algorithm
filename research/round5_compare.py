"""Round 5b: advice-list candidates vs v7, same backtester and adoption rule as earlier rounds.
Pre-registered candidates (nothing tuned after seeing results):
  N1  market-neutral 1-day reversal (rev1), weekly rebalance, deadband 0.5
  N2  market-neutral reversal composite (rev1 + o2c_rev + gapfade)/3, weekly rebalance, deadband 0.5
  N3  pooled ridge (10 features, h=10, alpha=1000, refit every 21d), directional, trade only if |expected 10d return| >= 15 bp
  N3m same predictions demeaned across assets (market-neutral)
  N4  same predictions, long-only
  Sleeve combos: v7 (tv 10%) + sleeve (tv 5%), only for sleeves with positive standalone Sharpe in BOTH train and validation.
Adoption rule vs v7: rolling 3y Sharpe median AND min higher; train and validation Sharpe no lower; worst rolling DD no worse
by >1pt; median rolling CAGR down <= 1pt.
"""
import warnings; warnings.filterwarnings("ignore")
from common import *

D = Data(); F = D.features()
trend_long = D.trend_signed().clip(lower=0)
T_v7 = tgt_matrix(trend_long, D)

def dead(S, thr=0.5): return S.where(S.abs() >= thr, 0.0)

# --- pooled ridge predictions (vol-normalised 10-day target)
H = 10
Y = D.fwd(H) / (D.vol20 * np.sqrt(H))
cols = list(F)
P, coefs = ridge_walk(F, Y, cols, h=H, alpha=1000.0)
P = pd.DataFrame(P, index=D.C.index, columns=A6)
print("final ridge coefficients (standardised features):", {c: round(float(b), 4) for c, b in zip(cols, coefs)})
exp10 = lambda X: X * D.vol20 * np.sqrt(H)                          # expected 10-day return
gate = lambda X: X.where(exp10(X).abs() >= 0.0015, 0.0)             # cost-aware threshold, 15 bp
P_mn = P.sub(P.mean(axis=1), axis=0)

CAND = {
    "v7 (reference)":            dict(T=T_v7),
    "N1 rev1 neutral weekly":    dict(T=tgt_matrix(dead(F["rev1"]), D, every=5)),
    "N2 reversal composite wk":  dict(T=tgt_matrix(dead((F["rev1"] + F["o2c_rev"] + F["gapfade"]) / 3), D, every=5)),
    "N3 ridge directional":      dict(T=tgt_matrix(gate(P), D)),
    "N3m ridge market-neutral":  dict(T=tgt_matrix(gate(P_mn), D)),
    "N4 ridge long-only":        dict(T=tgt_matrix(gate(P.clip(lower=0)), D)),
}
R, RET = {}, {}
for k, v in CAND.items():
    d = execute(v["T"], D); d2 = execute(v["T"], D, cost=1e-3)
    R[k] = {**summarize(d, D), "sh_2x_cost": met(d2.net)[0]}; RET[k] = d.net
# sanity: reference must reproduce the submitted v7 numbers (train 1.151 / validation 0.479)
assert abs(R["v7 (reference)"]["tr_sh"] - 1.151) < 2e-3 and abs(R["v7 (reference)"]["va_sh"] - 0.479) < 2e-3, "reference != v7"

# --- sleeve combos for sleeves positive in both windows (standalone)
for k in ("N1 rev1 neutral weekly", "N2 reversal composite wk", "N3m ridge market-neutral"):
    if R[k]["tr_sh"] > 0 and R[k]["va_sh"] > 0:
        key = f"v7 + 0.5x {k.split()[0]} sleeve"
        S_map = {"N1": dead(F["rev1"]), "N2": dead((F["rev1"] + F["o2c_rev"] + F["gapfade"]) / 3), "N3m": gate(P_mn)}
        T = T_v7 + tgt_matrix(S_map[k.split()[0]], D, tv=0.05, every=5 if k.startswith(("N1", "N2")) else 1)
        d = execute(T, D); d2 = execute(T, D, cost=1e-3); R[key] = {**summarize(d, D), "sh_2x_cost": met(d2.net)[0]}; RET[key] = d.net

df = pd.DataFrame(R).T
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(df[["tr_sh", "va_sh", "full_sh", "full_total", "roll_sh_min", "roll_sh_med", "roll_cagr_med", "roll_dd_worst",
          "ret_2020", "ret_2022", "sh_2x_cost", "gross", "cost_bps"]].round(3).to_string())
b = df.loc["v7 (reference)"]
print("\nAdoption rule vs v7:")
for k, r in df.iterrows():
    if k.startswith("v7 (ref"): continue
    ok = (r.roll_sh_med > b.roll_sh_med) & (r.roll_sh_min > b.roll_sh_min) & (r.tr_sh >= b.tr_sh) & (r.va_sh >= b.va_sh) \
         & (r.roll_dd_worst >= b.roll_dd_worst - 0.01) & (r.roll_cagr_med >= b.roll_cagr_med - 0.01)
    print(f"  {k:34s} {'PASS' if ok else 'fail'}")

# --- deflated Sharpe: probability true Sharpe > 0 after accounting for the number of strategies tried
sr_var = np.var([RET[k].mean() / RET[k].std() for k in RET])
print("\nDeflated Sharpe (P[true Sharpe > 0]) for v7 on the full development run; trial count is an assumption:")
for nt in (20, 50, 100):
    print(f"  N={nt:3d}: v7 {deflated_sharpe(RET['v7 (reference)'], nt, sr_var):.3f}")
corr = pd.DataFrame(RET).corr().round(2); print("\ndaily-return correlation with v7:", corr["v7 (reference)"].drop("v7 (reference)").to_dict())
