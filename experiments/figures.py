"""Paper figures (brief 9), generated from results/ only; written to figures/ (not committed: figures may
show patient-derived data and are regenerated). Each figure lists its sources in its docstring.

  fig3  fraction of cases certified / with true worst-fragment mTRE <= t vs shots, per setting (main result)
  fig4  true per-fragment mTRE vs shot by fragment volume (S1; minimax, fixed protocol, random)
  fig5  calibration: true mTRE vs calibrated 95% bound (S1, S4) and coverage by shot (S1-S4)
  fig6  views chosen at shots 2-6 over the 361-view candidate grid (S1; information policies)
  fig7  DeepFluoro per specimen: shots to certification at 2 mm per policy (M8 report)
  fig8  decision time per shot (local RTX 5070 runs)

Style: categorical slots in a fixed order (minimax blue, fixed protocol orange, random aqua, max-angle
yellow; every other policy muted gray), hairline solid grids, one y-axis per panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from experiments.m7_analysis import VOLUME_BINS, load  # noqa: E402
from x1nbv.runlog import finish_run, start_run  # noqa: E402

INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLOT = {"minimax": "#2a78d6", "fixed": "#eb6834", "random": "#1baf7a", "max_angle": "#eda100"}
LABEL = {"minimax": "Minimax (ours)", "fixed": "Fixed protocol", "random": "Random", "max_angle": "Max angle",
         "aopt": "A-opt", "dopt": "D-opt", "eopt": "E-opt", "eig_full": "EIG full", "eig_diag": "EIG diag",
         "gradient": "Gradient", "polypose": "PolyPose pairs"}
OTHER = "#b4b3ad"
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
SETTINGS = [("m7_s1", "S1 tracked"), ("m7_s2", "S2 untracked C-arm"), ("m7_s3", "S3 noise A = 0.5"), ("m7_deepfluoro_planning", "S4 real images")]


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": BASE, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def save(fig, out: Path, name: str) -> list[str]:
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def policy_line(ax, x, y, pol: str, emphasis=("minimax", "fixed", "random", "max_angle")):
    if pol in emphasis:
        ax.plot(x, y, color=SLOT[pol], lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7, zorder=3 + (pol == "minimax"))
    else:
        ax.plot(x, y, color=OTHER, lw=0.9, zorder=2)


def fig3(res: Path, out: Path, t: float = 2.0) -> list[str]:
    """Sources: results/m7_analysis/summary.json (curve_cert, curve_true at t; local certification rule)."""
    s = json.loads((res / "m7_analysis" / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.5), sharey=True)
    for j, (run, title) in enumerate(SETTINGS):
        r = s[run]
        T = r[f"t={t}"]
        for i, key in enumerate(("curve_cert", "curve_true")):
            ax = axes[i, j]
            curves = T[key]
            order = sorted(curves, key=lambda p: (p in SLOT, p == "minimax"))  # gray first, minimax on top
            for p in order:
                y = curves[p]
                policy_line(ax, np.arange(1, len(y) + 1), y, p)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(range(1, len(curves[order[0]]) + 1))
            if i == 0:
                ax.set_title(f"{title} (n = {r['n_cases']})")
            if i == 1:
                ax.set_xlabel("Shots")
        axes[0, 0].set_ylabel(f"Certified (bound ≤ {t:g} mm)")
        axes[1, 0].set_ylabel(f"True worst error ≤ {t:g} mm")
    handles = [plt.Line2D([], [], color=SLOT[p], lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7, label=LABEL[p]) for p in SLOT]
    handles.append(plt.Line2D([], [], color=OTHER, lw=0.9, label="Other policies"))
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return save(fig, out, f"fig3_certified_vs_shots_t{t:g}")


def per_body(run: Path) -> pd.DataFrame:
    d = load(run)
    vols = {p.stem: json.loads(p.read_text(encoding="utf-8"))["volumes_cm3"] for p in (run / "cases").glob("*.json")}
    rows = [{"case": r.case, "policy": r.policy, "seed": r.seed, "shot": r.shot, "body": k, "volume_cm3": vols[r.case][k], "true": t}
            for r in d.itertuples() for k, t in enumerate(r.true_mtre)]
    b = pd.DataFrame(rows)
    b["vbin"] = pd.cut(b.volume_cm3, VOLUME_BINS, right=False)
    return b


def fig4(res: Path, out: Path) -> list[str]:
    """Sources: results/m7_s1/per_shot.csv, results/m7_s1/cases/*.json (volumes)."""
    b = per_body(res / "m7_s1")
    b = b[b.policy.isin(["minimax", "fixed", "random"])]
    bins = list(b.vbin.cat.categories)
    fig, axes = plt.subplots(1, len(bins), figsize=(7.16, 2.1), sharey=True)
    for ax, vb in zip(axes, bins):
        g = b[b.vbin == vb]
        nb = g[["case", "body"]].drop_duplicates().shape[0]
        for p in ("random", "fixed", "minimax"):
            h = g[g.policy == p].groupby(["case", "body", "shot"]).true.median().reset_index()  # random: median over seeds
            q = h.groupby("shot").true.quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=SLOT[p], alpha=0.10, lw=0)
            policy_line(ax, q.index, q[0.5], p)
        ax.axhline(2.0, color=MUTED, lw=0.6, zorder=1)
        ax.set_yscale("log")
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        lo, hi = vb.left, vb.right
        ax.set_title(f"{lo:g}–{hi:g} cm³ (n = {nb})" if np.isfinite(hi) else f"≥ {lo:g} cm³ (n = {nb})")
        ax.set_xlabel("Shots")
        ax.set_xticks(range(1, 7))
    axes[0].set_ylabel("True fragment mTRE (mm)")
    handles = [plt.Line2D([], [], color=SLOT[p], lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7, label=LABEL[p]) for p in ("minimax", "fixed", "random")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return save(fig, out, "fig4_fragment_error_by_volume")


def fig5(res: Path, out: Path) -> list[str]:
    """Sources: results/m7_analysis/{m7_s1,m7_deepfluoro_planning}_bodies.csv (unique registrations; true
    mTRE, calibrated 95% bound, flags) and summary.json (coverage of unflagged bodies by shot)."""
    s = json.loads((res / "m7_analysis" / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.45]})
    lim = [0.05, 80.0]
    for ax, (run, title) in zip(axes[:2], [SETTINGS[0], SETTINGS[3]]):
        b = pd.read_csv(res / "m7_analysis" / f"{run}_bodies.csv")
        b = b[~b.flagged]
        ax.scatter(b.bound, b.true, s=2, color=SLOT["minimax"], alpha=0.15, lw=0, rasterized=True)
        ax.plot(lim, lim, color=INK2, lw=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, which="major", axis="both")
        ax.set_axisbelow(True)
        ax.set_xlabel("Calibrated 95% bound (mm)")
        cov = float((b.true <= b.bound).mean())
        ax.set_title(f"{title}\n{cov:.0%} below the bound")
    axes[0].set_ylabel("True fragment mTRE (mm)")
    ax = axes[2]
    for (run, title), col in zip(SETTINGS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]):
        c = s[run]["bodies"]["coverage_unflagged_by_shot"]
        x = sorted(int(k) for k in c)
        ax.plot(x, [c[str(k)] for k in x], color=col, lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7, label=title)
    ax.axhline(0.95, color=MUTED, lw=0.6)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(range(1, 7))
    ax.set_xlabel("Shots")
    ax.set_ylabel("Coverage (unflagged fragments)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return save(fig, out, "fig5_calibration")


def fig6(res: Path, out: Path) -> list[str]:
    """Sources: results/m7_s1/per_shot.csv (acquired view per shot)."""
    d = load(res / "m7_s1")
    pols = ["minimax", "aopt", "dopt", "gradient"]
    ang = np.arange(-45, 46, 5)
    fig, axes = plt.subplots(1, len(pols), figsize=(7.16, 2.0), sharey=True)
    for ax, p in zip(axes, pols):
        g = d[(d.policy == p) & (d.shot >= 2)]
        H = np.zeros((len(ang), len(ang)))
        for v in g.view:
            v = json.loads(v) if isinstance(v, str) else v
            H[int(round((v[1] + 45) / 5)), int(round((v[0] + 45) / 5))] += 1
        H /= max(g.groupby(["case", "seed"]).ngroups, 1)
        im = ax.imshow(H, origin="lower", extent=[-47.5, 47.5, -47.5, 47.5], cmap=BLUES, vmin=0, vmax=0.3, interpolation="nearest")
        ax.plot([0, 0, 0, 45, -45], [0, 25, -40, 0, 0], ls="none", marker="o", ms=3.5, mfc="none", mec=SLOT["fixed"], mew=0.9)
        ax.set_title(LABEL[p])
        ax.set_xlabel("Orbital (deg, + LAO)")
        ax.grid(False)
        ax.set_xticks([-45, 0, 45])
        ax.set_yticks([-45, 0, 45])
    axes[0].set_ylabel("Angular (deg, + cranial)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("Views per trajectory", color=INK2)
    cb.outline.set_visible(False)
    return save(fig, out, "fig6_selected_views")


def fig7(res: Path, out: Path, t: float = 2.0) -> list[str]:
    """Sources: results/m8_deepfluoro/per_specimen_policy.csv (experiments/m8_deepfluoro_report.py)."""
    f = res / "m8_deepfluoro" / "per_specimen_policy.csv"
    if not f.exists():
        return []
    d = pd.read_csv(f)
    d = d[d.t == t]
    pols = ["minimax", "aopt", "dopt", "gradient", "max_angle", "random", "polypose"]
    subs = sorted(d.subject.unique())
    budget = int(np.nanmax(d.shots_to_cert))  # censored value = budget + 1
    fig, axes = plt.subplots(1, len(subs), figsize=(7.16, 1.9), sharey=True)
    y = np.arange(len(pols))[::-1]
    for ax, sid in zip(axes, subs):
        g = d[d.subject == sid].set_index("policy")
        v = np.array([g.loc[p, "shots_to_cert"] if p in g.index else np.nan for p in pols])
        cols = [SLOT.get(p, OTHER) for p in pols]
        ax.barh(y, v, height=0.62, color=cols, edgecolor="white", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[p] for p in pols])
        ax.set_title(f"Specimen {sid:02d}")
        ax.set_xlim(0, budget + 0.3)
        ax.set_xticks(range(0, budget + 1, 2))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("Shots")
    fig.suptitle(f"Shots to certification at {t:g} mm (mean over start draws; {budget} = not certified within {budget - 1} shots)",
                 fontsize=7.5, color=INK2, y=1.02)
    fig.tight_layout()
    return save(fig, out, f"fig7_deepfluoro_per_specimen_t{t:g}")


def fig8(res: Path, out: Path) -> list[str]:
    """Sources: results/m7_main/per_shot.csv (local RTX 5070; uncached shots; view scoring when the path's
    candidate Hessians were computed)."""
    d = pd.read_csv(res / "m7_main" / "per_shot.csv")
    u = d[~d.cached.astype(bool)]
    reg = u.groupby("shot").reg_seconds.median()
    post = u.groupby("shot").post_seconds.median()
    plan = d[d.plan_seconds > 1.0].groupby("shot").plan_seconds.median().reindex(reg.index).fillna(0.0)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = reg.index.to_numpy()
    bottom = np.zeros(len(x))
    for vals, lab, col in ((reg, "Registration", SLOT["minimax"]), (post, "Posterior and bounds", SLOT["fixed"]),
                           (plan, "View scoring (361 candidates)", SLOT["random"])):
        ax.bar(x, vals.to_numpy(), bottom=bottom, width=0.55, color=col, edgecolor="white", linewidth=0.8, label=lab)
        bottom += vals.to_numpy()
    ax.set_xlabel("Shot (views registered)")
    ax.set_ylabel("Median time (s)")
    ax.set_xticks(x)
    ax.set_ylim(0, float(bottom.max()) * 1.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save(fig, out, "fig8_decision_time")


FIGS = {"fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    style()
    made = {}
    for name in args.only:
        made[name] = FIGS[name](Path(args.results), out)
        print(name, made[name], flush=True)
    finish_run(out, {"figures": made})


if __name__ == "__main__":
    main()
