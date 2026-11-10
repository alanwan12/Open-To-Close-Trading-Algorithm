"""Round 6 (2 pre-registered trials).
E1: v7 weights averaged over a neighbourhood: lookback sets {(42,84,168),(63,126,252),(84,168,336)} x sizing/cov window {15,20}.
    Goal is robustness to parameter choice, which in-sample metrics cannot show, so the bar is NON-INFERIORITY vs v7:
    every Sharpe measure within 0.03 of v7, worst rolling DD within 1pt, median rolling CAGR within 1pt.
E2: 50/50 blend of v7 and N4w (weekly-rebalanced long-only pooled ridge). Bar: the strict round-4/5 rule.
"""
import warnings; warnings.filterwarnings("ignore")
from common import *
D = Data(); F = D.features(); H = 10
LBS = [(42, 84, 168), (63, 126, 252), (84, 168, 336)]; WINS = [15, 20]
members = {}
for Ls in LBS:
    for w in WINS:
        members[(Ls, w)] = tgt_matrix(D.trend_signed(Ls).clip(lower=0), D, vs=D.ret.rolling(w).std(), cl=w)
T_v7 = members[((63, 126, 252), 20)]
T_E1 = sum(members.values()) / len(members)
Y = D.fwd(H) / (D.vol20 * np.sqrt(H))
P, _ = ridge_walk(F, Y, list(F), h=H, alpha=1000.0); P = pd.DataFrame(P, index=D.C.index, columns=A6)
S4 = P.clip(lower=0).where((P.clip(lower=0) * D.vol20 * np.sqrt(H)).abs() >= 0.0015, 0.0)
T_N4w = tgt_matrix(S4, D, every=5)
CAND = {"v7 (reference)": T_v7, "E1 neighbourhood ensemble": T_E1, "E2 50/50 v7 + N4w": 0.5 * T_v7 + 0.5 * T_N4w}
R = {}
for k, T in CAND.items():
    d = execute(T, D); R[k] = {**summarize(d, D), "sh_2x_cost": met(execute(T, D, cost=1e-3).net)[0]}
assert abs(R["v7 (reference)"]["tr_sh"] - 1.151) < 2e-3 and abs(R["v7 (reference)"]["va_sh"] - 0.479) < 2e-3
df = pd.DataFrame(R).T; pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(df[["tr_sh", "va_sh", "full_sh", "full_total", "roll_sh_min", "roll_sh_med", "roll_cagr_med", "roll_dd_worst", "ret_2020", "ret_2022", "sh_2x_cost", "gross", "cost_bps"]].round(3).to_string())
b = df.loc["v7 (reference)"]
r = df.loc["E1 neighbourhood ensemble"]
ni = all([r.tr_sh >= b.tr_sh - .03, r.va_sh >= b.va_sh - .03, r.roll_sh_min >= b.roll_sh_min - .03, r.roll_sh_med >= b.roll_sh_med - .03,
          r.sh_2x_cost >= b.sh_2x_cost - .03, r.roll_dd_worst >= b.roll_dd_worst - .01, r.roll_cagr_med >= b.roll_cagr_med - .01])
r2 = df.loc["E2 50/50 v7 + N4w"]
strict = (r2.roll_sh_med > b.roll_sh_med) & (r2.roll_sh_min > b.roll_sh_min) & (r2.tr_sh >= b.tr_sh) & (r2.va_sh >= b.va_sh) & (r2.roll_dd_worst >= b.roll_dd_worst - .01) & (r2.roll_cagr_med >= b.roll_cagr_med - .01)
print(f"\nE1 non-inferiority rule: {'PASS' if ni else 'fail'}    E2 strict rule: {'PASS' if strict else 'fail'}")
print("\nsensitivity: full-run Sharpe / train / val for each neighbourhood member vs the ensemble")
rows = {f"L={Ls} w={w}": (lambda d: dict(full=met(d.net)[0], train=summarize(d, D)['tr_sh'], val=summarize(d, D)['va_sh']))(execute(T, D)) for (Ls, w), T in members.items()}
s = pd.DataFrame(rows).T; s.loc["ENSEMBLE E1"] = dict(full=R["E1 neighbourhood ensemble"]["full_sh"], train=r.tr_sh, val=r.va_sh)
print(s.round(3).to_string()); m = s.drop("ENSEMBLE E1"); print(f"\nmembers: full-run Sharpe range {m.full.min():.2f}-{m.full.max():.2f}, median {m.full.median():.2f}; spread (max-min) {m.full.max()-m.full.min():.2f}")
