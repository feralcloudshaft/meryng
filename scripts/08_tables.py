#!/usr/bin/env python3
"""Emit report/tables.tex from out/results.json.

No number in the report is typed by hand: the tables are generated from the same
JSON the analysis wrote, so the paper cannot drift from the code.
"""
import json
from pathlib import Path

R = json.loads(Path("out/results.json").read_text())
L = []
def w(s=""): L.append(s)

def f(x, n=4):
    return "--" if x is None or (isinstance(x, float) and x != x) else f"{x:.{n}f}"

# ---- Table 1: classification error
w(r"\begin{tabular}{lrrrr}\toprule")
w(r"Estimator & MAE & RMSE & Bias & Corr.\ with truth \\ \midrule")
naive = [r for r in R["leg1_error"] if r["estimator"] == "naive 0.5"][0]["MAE"]
for r in R["leg1_error"]:
    nm = {"tick rule": "Tick rule", "BVC": "BVC", "naive 0.5": r"Naive $0.5$ baseline"}[r["estimator"]]
    w(f"{nm} & {f(r['MAE'])} & {f(r['RMSE'])} & {f(r['bias'])} & {f(r['corr'])} \\\\")
w(r"\midrule")
for r in R["leg1_error"][:2]:
    nm = {"tick rule": "Tick rule", "BVC": "BVC"}[r["estimator"]]
    w(f"\\textit{{{nm}: error reduction vs.\\ baseline}} & "
      f"\\multicolumn{{4}}{{l}}{{\\textit{{{100*(1-r['MAE']/naive):.1f}\\%}}}} \\\\")
w(r"\bottomrule\end{tabular}")
Path("report/tab1.tex").write_text("\n".join(L)); L.clear()

# ---- Table 2: by volatility quintile
w(r"\begin{tabular}{lrrr}\toprule")
w(r"Quintile & Mean trailing vol. & Tick-rule MAE & BVC MAE \\ \midrule")
for r in R["leg1_by_vol_quintile"]:
    w(f"{r['q']} & {f(r['vol'],2)} & {f(r['tick_MAE'],5)} & {f(r['bvc_MAE'],5)} \\\\")
w(r"\bottomrule\end{tabular}")
Path("report/tab2.tex").write_text("\n".join(L)); L.clear()

# ---- Table 3: VPIN
w(r"\begin{tabular}{lrrrrrr}\toprule")
w(r"VPIN computed from & Mean & S.d. & $\rho$ vs.\ true & $R^2$ vs.\ vol. & "
  r"Spearman vs.\ vol. & Tail recall \\ \midrule")
for r in R["leg2_vpin"]:
    nm = r["series"].replace("VPIN(", "").replace(")", "")
    w(f"{nm} & {f(r['mean'])} & {f(r['sd'])} & {f(r['corr_vs_true'])} & "
      f"{f(r['R2_vs_vol'])} & {f(r['spearman_vs_vol'])} & {f(r['tail_recall_95'])} \\\\")
w(r"\bottomrule\end{tabular}")
Path("report/tab3.tex").write_text("\n".join(L)); L.clear()

# ---- Table 4: event study
w(r"\begin{tabular}{lrr}\toprule")
w(r"Predictor & Raw AUC & AUC $\mid$ volatility quintile \\ \midrule")
for r in R["leg3a_events"]["results"]:
    w(f"{r['predictor'].replace('[baseline]','(baseline)')} & "
      f"{f(r['raw_AUC'])} & {f(r['conditional_AUC'])} \\\\")
w(r"\bottomrule\end{tabular}")
Path("report/tab4.tex").write_text("\n".join(L)); L.clear()

# ---- macros so prose numbers also come from the data
s = R["sample"]; e = R["leg3a_events"]
tick = [r for r in R["leg1_error"] if r["estimator"] == "tick rule"][0]
bvc = [r for r in R["leg1_error"] if r["estimator"] == "BVC"][0]
v = {r["series"]: r for r in R["leg2_vpin"]}
ev = {r["predictor"]: r for r in e["results"]}
m = {
    "Nbuckets": f"{s['buckets']:,}", "Ndays": str(s["days"]),
    "FirstDay": s["first_day"], "LastDay": s["last_day"],
    "TickMAE": f(tick["MAE"], 4), "BvcMAE": f(bvc["MAE"], 4), "NaiveMAE": f(naive, 4),
    "TickRed": f"{100*(1-tick['MAE']/naive):.1f}", "BvcRed": f"{100*(1-bvc['MAE']/naive):.1f}",
    "TickCorr": f(tick["corr"], 3), "BvcCorr": f(bvc["corr"], 3),
    "CorrBvcTrue": f(v["VPIN(BVC)"]["corr_vs_true"], 3),
    "CorrTickTrue": f(v["VPIN(tick rule)"]["corr_vs_true"], 3),
    "SpearBvcVol": f(v["VPIN(BVC)"]["spearman_vs_vol"], 3),
    "SpearTrueVol": f(v["VPIN(true signs)"]["spearman_vs_vol"], 3),
    "RtwoBvcVol": f(v["VPIN(BVC)"]["R2_vs_vol"], 3),
    "RtwoTrueVol": f(v["VPIN(true signs)"]["R2_vs_vol"], 3),
    "RecallBvc": f(v["VPIN(BVC)"]["tail_recall_95"], 4),
    "RecallTick": f(v["VPIN(tick rule)"]["tail_recall_95"], 3),
    "Nevents": f"{e['n_events']:,}",
    "AucBvcRaw": f(ev["VPIN(BVC)"]["raw_AUC"], 3),
    "AucBvcCond": f(ev["VPIN(BVC)"]["conditional_AUC"], 3),
    "AucTrueRaw": f(ev["VPIN(true signs)"]["raw_AUC"], 3),
    "AucTrueCond": f(ev["VPIN(true signs)"]["conditional_AUC"], 3),
    "AucRvRaw": f(ev["realized vol [baseline]"]["raw_AUC"], 3),
    "AucRvCond": f(ev["realized vol [baseline]"]["conditional_AUC"], 3),
}
Path("report/macros.tex").write_text(
    "\n".join(rf"\newcommand{{\{k}}}{{{val}}}" for k, val in m.items()))
print("wrote report/tab1-4.tex and report/macros.tex")

# ---- Table 5: parameter robustness (from scripts/09_param_robustness.py)
import glob
frames = [pd.read_json(f) for f in sorted(glob.glob("out/robust_*.json"))] \
         if (pd := __import__("pandas")) else []
if frames:
    rob = pd.concat(frames).sort_values(["buckets/day", "window"])
    L2 = [r"\begin{tabular}{rrrrrr}\toprule",
          r"Buckets/day & Window & $\rho$(BVC, true) & $\rho$(tick, true) & "
          r"Spearman(BVC, vol) & Tail recall \\ \midrule"]
    prev = None
    for _, r in rob.iterrows():
        if prev is not None and r["buckets/day"] != prev:
            L2.append(r"\midrule")
        prev = r["buckets/day"]
        L2.append(f"{int(r['buckets/day'])} & {int(r['window'])} & "
                  f"{r['corr(BVC,true)']:.4f} & {r['corr(tick,true)']:.4f} & "
                  f"{r['spear(BVC,vol)']:.4f} & {r['tail_recall(BVC)']:.4f} \\\\")
    L2.append(r"\bottomrule\end{tabular}")
    Path("report/tab5.tex").write_text("\n".join(L2))
    print("wrote report/tab5.tex")
