"""Round 5b follow-up (2 more trials, same adoption rule as round5_compare.py):
  N4w  pooled ridge long-only, weekly rebalance (cost control; same mechanism used for N1/N2)
  N5   50/50 blend of v7 and N4 target weights"""
import warnings; warnings.filterwarnings("ignore")
from common import *
D = Data(); F = D.features(); H = 10
T_v7 = tgt_matrix(D.trend_signed().clip(lower=0), D)
Y = D.fwd(H) / (D.vol20 * np.sqrt(H))
P, _ = ridge_walk(F, Y, list(F), h=H, alpha=1000.0); P = pd.DataFrame(P, index=D.C.index, columns=A6)
gate = lambda X: X.where((X * D.vol20 * np.sqrt(H)).abs() >= 0.0015, 0.0)
S4 = gate(P.clip(lower=0)); T4 = tgt_matrix(S4, D); T4w = tgt_matrix(S4, D, every=5)
CAND = {"v7 (reference)": T_v7, "N4 ridge long-only (daily)": T4, "N4w ridge long-only weekly": T4w, "N5 50/50 v7 + N4": 0.5 * T_v7 + 0.5 * T4}
R, RET = {}, {}
for k, T in CAND.items():
    d = execute(T, D); R[k] = {**summarize(d, D), "sh_2x_cost": met(execute(T, D, cost=1e-3).net)[0]}; RET[k] = d.net
df = pd.DataFrame(R).T; pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(df[["tr_sh", "va_sh", "full_sh", "full_total", "roll_sh_min", "roll_sh_med", "roll_cagr_med", "roll_dd_worst", "ret_2020", "ret_2022", "sh_2x_cost", "gross", "cost_bps"]].round(3).to_string())
b = df.loc["v7 (reference)"]; print("\nAdoption rule vs v7:")
for k, r in df.iterrows():
    if k.startswith("v7 (ref") or "(daily)" in k: continue
    ok = (r.roll_sh_med > b.roll_sh_med) & (r.roll_sh_min > b.roll_sh_min) & (r.tr_sh >= b.tr_sh) & (r.va_sh >= b.va_sh) & (r.roll_dd_worst >= b.roll_dd_worst - 0.01) & (r.roll_cagr_med >= b.roll_cagr_med - 0.01)
    print(f"  {k:32s} {'PASS' if ok else 'fail'}")
