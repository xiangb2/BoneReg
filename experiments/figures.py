"""Paper figures (brief 9), generated from results/ only; written to figures/ (not committed: figures may
show patient-derived data and are regenerated). Each figure lists its sources in its docstring.

  fig2  one S1 case after the AP shot: estimated fragments, predicted worst-fragment bound of every second view,
        per-fragment bounds after the fixed protocol's and minimax's second view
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
DOPT_COLOR = "#7b3294"  # D-optimal design where it is drawn apart from the other criteria (fig3)
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
SETTINGS = [("m7_s1", "S1 tracked"), ("m7_s2", "S2 untracked C-arm"), ("m7_s3", "S3 lower noise"), ("m7_deepfluoro_planning", "S4 real images")]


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


FRAG_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442"]  # Okabe-Ito, by fragment tag F1..
STATIC_BONE = "#d9d6cc"


def fragment_tags(volumes) -> dict[int, int]:
    """Fragment index -> tag number (1 = largest), as in figures 1 and 2."""
    order = np.argsort(-np.asarray(volumes, dtype=float))
    return {int(k): i + 1 for i, k in enumerate(order)}


def _shaded_mesh(ax, parts, light=(0.25, -1.0, 0.55)):
    """Draw [(vertices, faces, colour)] as one depth-sorted Poly3DCollection with Lambert shading."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    L = np.asarray(light, dtype=float)
    L /= np.linalg.norm(L)
    tris, cols = [], []
    for v, f, c in parts:
        tri = v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        s = 0.42 + 0.58 * np.abs(n @ L)
        tris.append(tri)
        cols.append(np.clip(s[:, None] * np.asarray(matplotlib.colors.to_rgb(c))[None], 0, 1))
    tri, col = np.concatenate(tris), np.concatenate(cols)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors="none", linewidths=0))
    V = tri.reshape(-1, 3)
    mid, r = (V.max(0) + V.min(0)) / 2, (V.max(0) - V.min(0)).max() / 2
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)
    ax.set_box_aspect((1, 1, 1))


def _bound_bars(ax, values, colors, labels, title):
    x = np.arange(len(values))
    ax.bar(x, values, width=0.62, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(2.0, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1", "$\\delta$=2", "5", "10", "20"])  # the threshold labelled on the axis, clear of the bars
    ax.minorticks_off()
    ax.set_ylim(0.4, 40)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.2)
    ax.tick_params(labelsize=6)


def fig1(res: Path, out: Path) -> list[str]:
    """Overview of the sequential loop on one S1 test case (the case of figure 2). Sources:
    results/fig1_overview (experiments/fig1_overview.py; surface meshes in cache/fig1_overview, patient-derived),
    results/fig2_identifiability (summary.json, fragments.csv, candidates.csv; AP image and fragment footprints in
    cache/fig2_identifiability)."""
    from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

    s2 = json.loads((res / "fig2_identifiability" / "summary.json").read_text(encoding="utf-8"))
    frag = pd.read_csv(res / "fig2_identifiability" / "fragments.csv")
    cand = pd.read_csv(res / "fig2_identifiability" / "candidates.csv")
    case = s2["case"]
    meshes = np.load(Path("cache/fig1_overview") / f"{case}_meshes.npz")
    c2 = Path("cache/fig2_identifiability")
    img, foot = np.load(c2 / f"{case}_ap_measured.npy"), np.load(c2 / f"{case}_ap_footprints.npy")
    K = len(frag)
    tag = fragment_tags(frag.volume_cm3)
    col = {k: FRAG_COLORS[tag[k] - 1] for k in range(K)}
    order = sorted(range(K), key=lambda k: tag[k])

    fig = plt.figure(figsize=(7.16, 3.9))
    T = fig.transFigure

    def title(x, y, t, sub=None):
        fig.text(x, y, t, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="bottom")
        if sub:
            fig.text(x, y - 0.006, sub, fontsize=6.2, color=INK2, ha="left", va="top", linespacing=1.2)

    def farrow(p, q, conn="arc3"):
        fig.patches.append(FancyArrowPatch(p, q, transform=T, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK2,
                                           connectionstyle=conn, shrinkA=0, shrinkB=0))

    top, bot = 0.935, 0.425  # title baselines of the two rows
    # (a) pre-operative CT segmented into fragments (posterior view, as the images: columns run to the patient's right)
    title(0.005, top, "(a) Pre-operative CT", "segmented into fragments")
    ax = fig.add_axes([-0.025, 0.50, 0.27, 0.40], projection="3d")
    parts = [(meshes["static_v"], meshes["static_f"], STATIC_BONE)] + [(meshes[f"frag{k}_v"], meshes[f"frag{k}_f"], col[k]) for k in range(K)]
    _shaded_mesh(ax, parts)
    ax.view_init(elev=8, azim=-90)
    ax.set_axis_off()

    # legend under (a): fragment colours and volumes
    title(0.005, bot, "Fragments", "posterior view, as the images")
    for i, k in enumerate(order):
        y = 0.305 - i * 0.042
        fig.patches.append(Rectangle((0.012, y), 0.016, 0.026, transform=T, fc=col[k], ec="none"))
        fig.text(0.034, y + 0.013, f"F{tag[k]}  {frag.volume_cm3[k]:.0f} cm$^3$ (moving)", fontsize=6.2, color=INK, va="center")
    y = 0.305 - K * 0.042
    fig.patches.append(Rectangle((0.012, y), 0.016, 0.026, transform=T, fc=STATIC_BONE, ec="none"))
    fig.text(0.034, y + 0.013, "static bone (anchor)", fontsize=6.2, color=INK, va="center")

    # (b) acquire a view: C-arm geometry (source posterior, detector anterior; orbital and angular rotation)
    title(0.255, top, "(b) Acquire a view", "AP first, then the planned view")
    ax = fig.add_axes([0.255, 0.48, 0.19, 0.39])
    ax.set_xlim(-1.55, 1.45)
    ax.set_ylim(-1.32, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-1.05, -0.33), 2.1, 0.07, fc=BASE, ec="none"))  # table
    ax.add_patch(Ellipse((0, -0.08), 1.25, 0.42, fc="#f3f1ea", ec=INK2, lw=0.7))  # patient (supine)
    ax.add_patch(Arc((0, 0.05), 2.1, 2.1, theta1=-125, theta2=125, lw=5.5, color="#b9b7ad"))  # C-arm
    ax.add_patch(Polygon([(0, -0.9), (-0.4, 0.88), (0.4, 0.88)], closed=True, fc=SLOT["minimax"], alpha=0.16, ec="none"))  # beam
    ax.add_patch(Rectangle((-0.13, -1.06), 0.26, 0.16, fc=INK2, ec="none"))  # source (posterior)
    ax.add_patch(Rectangle((-0.42, 0.88), 0.84, 0.1, fc=INK, ec="none"))  # detector (anterior)
    ax.add_patch(FancyArrowPatch((0.86, -0.72), (0.86, 0.78), connectionstyle="arc3,rad=0.38", arrowstyle="<|-|>", mutation_scale=7,
                                 lw=0.9, color=SLOT["minimax"]))
    ax.text(1.2, 0.05, "orbital", fontsize=6, color=SLOT["minimax"], ha="left", va="center", rotation=90)
    ax.text(0.0, -1.14, "X-ray source", fontsize=5.8, color=INK2, ha="center", va="top")
    ax.text(0.0, 0.8, "detector", fontsize=5.8, color=INK2, ha="center", va="top")
    ax.text(-1.52, 0.72, "angular:\ncranial/caudal\ntilt", fontsize=5.8, color=INK2, ha="left", va="top", linespacing=1.15)

    # (c) register all fragments to all views
    title(0.49, top, "(c) Register all fragments", "to all acquired views (tempered MAP)")
    ax = fig.add_axes([0.49, 0.48, 0.205, 0.39])
    ax.imshow(img, cmap="gray_r", interpolation="bilinear")
    for k in range(K):
        f = foot[k]
        if f.max() <= 0:
            continue
        ax.contour(f, levels=[0.15 * f.max()], colors=[col[k]], linewidths=0.9)
        w = np.clip(f, 0, None)
        yy, xx = np.indices(f.shape)
        cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
        ax.text(cx, cy, f"F{tag[k]}", color="white", fontsize=6, ha="center", va="center", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.03, 0.97, "AP shot", transform=ax.transAxes, color="white", fontsize=6.2, fontweight="bold", va="top")

    # (d) calibrated 95% bound per fragment, after the AP shot
    title(0.74, top, "(d) Calibrated 95% bounds", "per fragment (mm), after the AP shot")
    ax = fig.add_axes([0.79, 0.52, 0.2, 0.33])
    _bound_bars(ax, [frag.bound_after_ap[k] for k in order], [col[k] for k in order], [f"F{tag[k]}" for k in order], "")

    # (e) certified? (local and stable rules)
    bx, by, bw, bh = 0.755, 0.07, 0.237, 0.33
    fig.patches.append(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.004,rounding_size=0.012", transform=T,
                                      fc="white", ec=SLOT["minimax"], lw=1.1))
    fig.text(bx + 0.012, by + bh - 0.05, "(e) Certified?", fontsize=7.2, fontweight="bold", color=INK, va="bottom")
    fig.text(bx + 0.012, by + bh - 0.065,
             "95% bound on the worst fragment's\nerror $\\leq\\delta$, no implausible or\nambiguous fragment and, for the\nstable rule, no fragment moved\nbeyond its bound",
             fontsize=6.1, color=INK2, va="top", linespacing=1.25)
    fig.text(bx + 0.012, by + 0.02, "yes: stop with the fragment\nposes and their certified bounds", fontsize=6.1, color=INK, va="bottom",
             fontweight="bold", linespacing=1.25)

    # (f) plan the next view: predicted worst-fragment bound of every candidate, minimax choice
    title(0.5, bot, "(f) Plan the next view", "predicted worst-fragment bound\n(mm), 361 candidate views")
    ax = fig.add_axes([0.535, 0.075, 0.135, 0.235])
    H = np.full((19, 19), np.nan)
    for r in cand.itertuples():
        H[int(round((r.angular + 45) / 5)), int(round((r.orbital + 45) / 5))] = r.case_bound
    vmax = float(np.nanpercentile(H, 95))
    im = ax.imshow(H, origin="lower", extent=[-47.5, 47.5, -47.5, 47.5], cmap=BLUES, vmin=float(np.nanmin(H)), vmax=vmax, interpolation="nearest")
    ch = s2["choices"]["minimax"]
    ax.plot(*ch, marker="*", ms=9, mfc=SLOT["minimax"], mec="white", mew=0.8, ls="none", zorder=4, clip_on=False)
    ax.plot(0, 0, marker="s", ms=4, mfc="white", mec=INK2, mew=0.6, ls="none")
    ax.set_xticks([-45, 0, 45])
    ax.set_yticks([-45, 0, 45])
    ax.tick_params(labelsize=5.8)
    ax.set_xlabel("orbital (deg)", fontsize=6, labelpad=1)
    ax.set_ylabel("angular (deg)", fontsize=6, labelpad=0)
    ax.grid(False)
    cax = fig.add_axes([0.675, 0.075, 0.008, 0.235])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)

    # (g) predicted bounds after the planned (minimax) view
    title(0.255, bot, "(g) After the planned view",
          f"predicted bounds (mm); $\\bigstar$ view at\norbital {ch[0]:+.0f}$^\\circ$, angular {ch[1]:+.0f}$^\\circ$")
    ax = fig.add_axes([0.295, 0.075, 0.15, 0.235])
    _bound_bars(ax, [frag.bound_after_minimax[k] for k in order], [col[k] for k in order], [f"F{tag[k]}" for k in order], "")

    # flow arrows: a -> b -> c -> d -> e -> f -> g -> b (next shot)
    ym = 0.68
    farrow((0.215, ym), (0.252, ym))
    farrow((0.447, ym), (0.487, ym))
    farrow((0.698, ym), (0.745, ym))
    farrow((0.865, 0.475), (0.865, by + bh + 0.006))
    fig.text(0.731, 0.2, "no", fontsize=6.2, color=INK2, ha="center", va="bottom")
    farrow((bx - 0.004, 0.19), (0.71, 0.19))
    farrow((0.488, 0.19), (0.455, 0.19))
    fig.lines.append(plt.Line2D([0.258, 0.236], [0.19, 0.19], transform=T, color=INK2, lw=1.0))
    farrow((0.236, 0.19), (0.236, 0.475))
    fig.text(0.242, 0.33, "next shot", fontsize=6.2, color=INK2, ha="left", va="center", rotation=90)
    return save(fig, out, "fig1_overview")


def fig2(res: Path, out: Path) -> list[str]:
    """Sources: results/fig2_identifiability (candidates.csv, fragments.csv, summary.json; experiments/
    fig2_identifiability.py) and its cache/fig2_identifiability AP image and fragment footprints (patient-derived,
    not committed)."""
    src = res / "fig2_identifiability"
    if not (src / "summary.json").exists():
        return []
    s = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    cand, frag = pd.read_csv(src / "candidates.csv"), pd.read_csv(src / "fragments.csv")
    cache = Path("cache/fig2_identifiability")
    img_f, foot_f = cache / f"{s['case']}_ap_measured.npy", cache / f"{s['case']}_ap_footprints.npy"
    order = np.argsort(-frag.volume_cm3.to_numpy())  # F1 = largest
    tag = {int(k): f"F{i + 1}" for i, k in enumerate(order)}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.0, 1.18, 1.35]})
    # (a) AP image with fragment outlines
    ax = axes[0]
    ax.grid(False)
    if img_f.exists() and foot_f.exists():
        img, foot = np.load(img_f), np.load(foot_f)
        ax.imshow(img, cmap="gray_r", interpolation="bilinear")
        for k in range(foot.shape[0]):
            f = foot[k]
            if f.max() <= 0:
                continue
            ax.contour(f, levels=[0.15 * f.max()], colors=[FRAG_COLORS[int(tag[k][1:]) - 1]], linewidths=0.8)
            w = np.clip(f, 0, None)
            yy, xx = np.indices(f.shape)
            cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
            ax.text(cx, cy, tag[k], color="white", fontsize=6.5, ha="center", va="center", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) AP shot, estimated fragments")
    # (b) predicted worst-fragment bound for every candidate second view
    ax = axes[1]
    ax.grid(False)
    ang = np.arange(-45, 46, 5)
    H = np.full((len(ang), len(ang)), np.nan)
    for r in cand.itertuples():
        H[int(round((r.angular + 45) / 5)), int(round((r.orbital + 45) / 5))] = r.case_bound
    vmax = float(np.nanpercentile(H, 95))
    im = ax.imshow(H, origin="lower", extent=[-47.5, 47.5, -47.5, 47.5], cmap=BLUES, vmin=float(np.nanmin(H)), vmax=vmax,
                   interpolation="nearest")
    ax.plot(0, 0, marker="s", ms=4.5, mfc="white", mec=INK2, mew=0.7, ls="none")
    ax.annotate("AP", (0, 0), xytext=(0, -9), textcoords="offset points", fontsize=6.5, color="white", ha="center")
    ch = s["choices"]
    marks = [("minimax", "*", 9, SLOT["minimax"], "Minimax"), ("fixed", "o", 5, SLOT["fixed"], "Fixed (inlet)"),
             ("max_angle", "D", 4.5, SLOT["max_angle"], "Max angle"), ("dopt", "^", 5, INK2, "D-/A-opt")]
    for p, m, ms, col, lab in marks:
        ax.plot(*ch[p], marker=m, ms=ms, mfc=col, mec="white", mew=0.8, ls="none", label=lab, zorder=4, clip_on=False)
    ax.set_xlabel("Orbital (deg, + LAO)")
    ax.set_ylabel("Angular (deg, + cranial)")
    ax.set_xticks([-45, 0, 45])
    ax.set_yticks([-45, 0, 45])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handletextpad=0.2, columnspacing=0.8, fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03, extend="max")
    cb.set_label("Worst-fragment bound (mm)", color=INK2, fontsize=6.5)
    cb.outline.set_visible(False)
    ax.set_title("(b) Value of each second view")
    # (c) per-fragment bound after AP and after each policy's second view
    ax = axes[2]
    x = np.arange(len(order))
    cols = [("bound_after_ap", "AP only", BASE), ("bound_after_fixed", "+ fixed (inlet)", SLOT["fixed"]),
            ("bound_after_minimax", "+ minimax view", SLOT["minimax"])]
    w = 0.26
    for i, (c, lab, col) in enumerate(cols):
        ax.bar(x + (i - 1) * w, frag[c].to_numpy()[order], width=w * 0.92, color=col, edgecolor="white", linewidth=0.5, label=lab)
    ax.axhline(2.0, color=INK2, lw=0.8, ls=(0, (3, 2)), label="2 mm")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{tag[int(k)]}\n{frag.volume_cm3[int(k)]:.0f} cm$^3$" for k in order], fontsize=6.5)
    ax.set_ylabel("95% bound on mTRE (mm)")
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=6.5, handlelength=1.4, columnspacing=0.8)
    ax.set_title("(c) Per-fragment bounds")
    fig.tight_layout(w_pad=1.2)
    return save(fig, out, "fig2_identifiability")


def fig3(res: Path, out: Path, t: float = 2.0) -> list[str]:
    """Sources: results/m7_robustness/summary.json (curves at 2 mm: correct certification under the stable rule,
    true worst-fragment mTRE <= 2 mm; each policy drawn up to its last acquired shot: fixed protocol 5, PolyPose
    pairs 2); case counts from results/m7_analysis/summary.json."""
    s = json.loads((res / "m7_robustness" / "summary.json").read_text(encoding="utf-8"))
    n = json.loads((res / "m7_analysis" / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.5), sharey=True)
    for j, (run, title) in enumerate(SETTINGS):
        r = s[run]
        for i, key in enumerate(("correct_stable", "true")):
            ax = axes[i, j]
            curves = r["curves"][key]
            order = sorted(curves, key=lambda p: (p in SLOT, p == "dopt", p == "minimax"))  # grey first, minimax on top
            for p in order:
                y = curves[p][: r["n_shots"][p]]
                if p == "dopt":  # the strongest whole-model criterion, drawn apart from the grey ones
                    ax.plot(np.arange(1, len(y) + 1), y, color=DOPT_COLOR, lw=1.2, ls="--", zorder=3)
                else:
                    policy_line(ax, np.arange(1, len(y) + 1), y, p)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(range(1, r["budget"] + 1))
            if i == 0:
                ax.set_title("S4 real (5 specimens × 4)" if run == "m7_deepfluoro_planning" else f"{title} (n = {n[run]['n_cases']})")
            if i == 1:
                ax.set_xlabel("Shots")
        axes[0, 0].set_ylabel(f"Correctly certified ({t:g} mm)")
        axes[1, 0].set_ylabel(f"True worst error ≤ {t:g} mm")
    handles = [plt.Line2D([], [], color=SLOT[p], lw=1.5, marker="o", ms=3.5, mec="white", mew=0.7, label=LABEL[p]) for p in SLOT]
    handles.append(plt.Line2D([], [], color=DOPT_COLOR, lw=1.2, ls="--", label="D-opt"))
    handles.append(plt.Line2D([], [], color=OTHER, lw=0.9, label="Other policies"))
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.06))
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
    ax.set_ylabel("Coverage")
    ax.set_title("Unflagged fragments")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(w_pad=1.5)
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


def fig9(res: Path, out: Path) -> list[str]:
    """Detecting wrong registrations and stopping on the certificate (S1, exploratory). Sources:
    results/m7_failure_detection/summary.json, results/m7_stop_rules/summary.json. (a) ROC of the run-time signals for
    a gross failure (fragment registrations from the second view on) with the operating points of the run's rules;
    (b) the same among fragments whose calibrated bound is <= 2 mm (confident stratum); (c) first 2 mm certificates
    that were false, pooled over all policies, under four stop rules (case-bootstrap 95% CI), with the number of
    correct first certificates."""
    s = json.loads((res / "m7_failure_detection" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]
    sr = json.loads((res / "m7_stop_rules" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]["rules"]
    names = {"shift": "shift (mm)", "instability": "shift / bound", "ambiguity": "ambiguity", "prior_distance": "prior distance",
             "start_disagreement": "start disagreement", "local_bound": "calibrated bound", "local_misfit": "local misfit"}
    cols = {"shift": INK, "instability": SLOT["minimax"], "ambiguity": FRAG_COLORS[1], "prior_distance": FRAG_COLORS[2],
            "start_disagreement": FRAG_COLORS[3], "local_bound": INK2, "local_misfit": FRAG_COLORS[4]}
    fig = plt.figure(figsize=(7.16, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], left=0.065, right=0.99, top=0.9, bottom=0.36, wspace=0.42)
    rules = (("flags", "o", "flags"), ("instability", "^", "shift > bound"), ("flags_or_instability", "s", "either"))
    for j, (sig_src, rule_src, title) in enumerate(((s["signals"], s["rules"], "(a) All fragments"),
                                                     (s["confident_stratum"]["signals"], s["confident_stratum"]["rules"],
                                                      "(b) Bound $\\leq$ 2 mm"))):
        ax = fig.add_subplot(gs[0, j])
        for sig, lab in names.items():
            v = sig_src[sig]
            # legend label carries both AUCs (all fragments; bound <= 2 mm)
            both = f"{lab}  {s['signals'][sig]['auc']:.2f} / {s['confident_stratum']['signals'][sig]['auc']:.2f}"
            ax.plot(v["roc"]["fpr"], v["roc"]["tpr"], color=cols[sig], lw=1.7 if sig == "shift" else 1.0,
                    ls={"local_bound": "--", "local_misfit": ":"}.get(sig, "-"), label=both)
        for rule, m, lab in rules:
            r = rule_src[rule]
            ax.plot(1 - r["specificity"], r["sensitivity"], marker=m, ms=5, mfc="white", mec=INK, mew=1.0, ls="none", zorder=5, label=lab)
        ax.plot([0, 1], [0, 1], color=BASE, lw=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("False-positive rate")
        if j == 0:
            ax.set_ylabel("True-positive rate (gross failures)")
        ax.set_title(title)
        if j == 0:
            hs, ls_ = ax.get_legend_handles_labels()
    op_labels = [lab for _, _, lab in rules]
    sig_h = [h for h, l in zip(hs, ls_) if l not in op_labels]
    op_h = [h for h, l in zip(hs, ls_) if l in op_labels]
    fig.legend(handles=sig_h, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=3, fontsize=6.0, frameon=False, handlelength=1.8,
               title="signal   AUC: all fragments / bound $\\leq$ 2 mm", title_fontsize=6.2, columnspacing=1.4)
    fig.legend(handles=op_h, loc="lower left", bbox_to_anchor=(0.665, 0.0), ncol=1, fontsize=6.0, frameon=False, handletextpad=0.3,
               title="rule of the run", title_fontsize=6.2)
    ax = fig.add_subplot(gs[0, 2])
    order = [("local", "local"), ("local_from3", "local, not\nbefore shot 3"), ("local_twice", "local at two\nshots in a row"),
             ("stable", "stable\n(shift $\\leq$ bound)")]
    # own colours (not the signal colours of (a), (b)): correct dark grey, false in two reds, no stop light grey
    segs = [("n_correct", "correct", INK2), ("n_false_t_to_gross", "false, 2-5 mm", "#f4a582"),
            ("n_false_gross", "false, > 5 mm", "#b2182b"), ("n_none", "no stop in 5 shots", GRID)]
    y = np.arange(len(order))[::-1]
    ax.set_axisbelow(True)
    for yi, (r, _) in zip(y, order):
        q = sr[r]["pooled"]
        left = 0.0
        for key, lab, col in segs:
            w = q[key] / q["n_traj"]
            ax.barh(yi, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.6, label=lab if yi == y[0] else None)
            left += w
        ax.text(1.02, yi, f"{100 * q['false_share']:.0f}%", va="center", ha="left", fontsize=6.0, color=INK)
    ax.text(1.02, len(order) - 0.35, "false\nshare", va="bottom", ha="left", fontsize=5.6, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in order], fontsize=5.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(f"First certificates ({sr['local']['pooled']['n_traj']} trajectories)")
    hc, lc = ax.get_legend_handles_labels()
    fig.legend(hc, lc, loc="lower left", bbox_to_anchor=(0.8, 0.0), ncol=1, fontsize=6.0, frameon=False, handlelength=1.0,
               title="first certificate", title_fontsize=6.2)
    ax.set_title("(c) Stop rules, all policies")
    return save(fig, out, "fig9_failure_detection")


def pct_txt(x: float) -> str:
    return f"{100 * x:.0f}%"


def graphical_abstract(res: Path, out: Path) -> list[str]:
    """Medical Image Analysis graphical abstract (13 x 5 cm; >= 1328 x 531 px). Left: the loop; right: S1, first
    2 mm certificates that were false, pooled over all policies, without and with the stability check. Sources:
    results/m7_robustness/summary.json (false stops), results/m7_analysis/summary.json (case count)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    s = json.loads((res / "m7_robustness" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]
    n = json.loads((res / "m7_analysis" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]["n_cases"]
    fig = plt.figure(figsize=(13 / 2.54, 5 / 2.54))
    ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 40)
    ax.axis("off")
    steps = [(12, 31, "Acquire a view"), (38, 31, "Register all\nfragments"),
             (38, 10, "Calibrated bound,\nflags, stability\nunder the new view"),
             (12, 10, "Trusted: stop.\nElse plan the view\nminimising the\nworst bound")]
    for i, (x, y, t) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x - 10, y - 7), 20, 14, boxstyle="round,pad=0.3,rounding_size=1.5", fc="white",
                                    ec=SLOT["minimax"] if i in (2, 3) else BASE, lw=1.1))
        ax.text(x, y, t, ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.15)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        (xa, ya, _), (xb, yb, _) = steps[a], steps[b]
        p = (xa + (10.6 if xb > xa else -10.6 if xb < xa else 0), ya + (-7.6 if yb < ya else 7.6 if yb > ya else 0))
        q = (xb - (10.6 if xb > xa else -10.6 if xb < xa else 0), yb - (-7.6 if yb < ya else 7.6 if yb > ya else 0))
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2))
    a2 = fig.add_axes([0.62, 0.2, 0.33, 0.62])
    bars = []
    for rule, label, col in (("horizon_local", "bound + flags", BASE), ("horizon_stable", "+ stability\ncheck", SLOT["minimax"])):
        st = s[rule]["stop"]
        pols = [p for p in st if p != "polypose"]
        nf, nc = sum(st[p]["n_false_at_stop"] for p in pols), sum(st[p]["n_certified"] for p in pols)
        bars.append((label, nf / nc, f"{nf}/{nc}", col))
    xs = np.arange(len(bars))
    a2.set_axisbelow(True)
    a2.bar(xs, [b[1] for b in bars], width=0.55, color=[b[3] for b in bars])
    for x0, (_, v, cnt, _) in zip(xs, bars):
        a2.text(x0, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
        a2.text(x0, v + 0.055, cnt, ha="center", va="bottom", fontsize=5, color=INK2)
    a2.set_xticks(xs)
    a2.set_xticklabels([b[0] for b in bars], fontsize=6)
    a2.set_xlim(-0.6, len(bars) - 0.4)
    a2.set_ylim(0, 0.32)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a2.tick_params(labelsize=5.5)
    a2.set_ylabel("False stops (first\n2 mm certificate wrong)", fontsize=5.8)
    a2.set_title(f"{n} fracture cases, all view policies", fontsize=6.2)
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"graphical_abstract.{ext}"
        fig.savefig(p, dpi=400)  # 13 x 5 cm at 400 dpi = 2047 x 787 px
        paths.append(str(p))
    plt.close(fig)
    return paths


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8,
        "fig9": fig9, "graphical_abstract": graphical_abstract}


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
