"""Paper figures (brief 9), generated from results/ only; written to figures/ (not committed: figures may
show patient-derived data and are regenerated). Each figure lists its sources in its docstring.

  fig1  the question: the setting, confidently wrong bounds, evidence across views, the loop and three questions
  fig2  the method on one S1 case: image formation, registration, rendered derivatives, planning, the certificate
        along the case's logged trajectory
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
LABEL = {"minimax": "Minimax (ours)", "fixed": "Clinical protocol", "random": "Random", "max_angle": "Max separation",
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


OK_COLOR, BAD_COLOR = "#2a78d6", "#c8402a"  # figure 1: correct and wrong estimates
Q_COLORS = ("#2a78d6", "#c8402a", "#1a9b6c")  # figure 1: research questions Q1-Q3
EXAMPLE_CASE, EXAMPLE_POLICY = "pengwin031", "minimax"  # the case of figures 1 and 2 (results/fig2_identifiability)


def _thumb(fig, rect, img, cmap="gray_r", clip=(1.0, 99.5), vmin=None, vmax=None):
    """Image panel without axes; grey images are clipped at percentiles for display."""
    ax = fig.add_axes(rect)
    if img.ndim == 2 and vmin is None:
        vmin, vmax = np.percentile(img, clip)
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_color(BASE)
        sp.set_linewidth(0.5)
    return ax


def _outlines(ax, foot, colors, tags=None, lw=0.8, fs=5.2):
    for k in range(foot.shape[0]):
        f = foot[k]
        if f.max() <= 0:
            continue
        ax.contour(f, levels=[0.15 * f.max()], colors=[colors[k]], linewidths=lw)
        if tags is not None:
            w = np.clip(f, 0, None)
            yy, xx = np.indices(f.shape)
            cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
            ax.text(cx, cy, f"F{tags[k]}", color="white", fontsize=fs, ha="center", va="center", fontweight="bold")


def _colour_composite(frags, colors):
    """RGB image of the fragment DRRs, each tinted with its fragment colour."""
    rgb = np.ones(frags.shape[1:] + (3,))
    for f, c in zip(frags, colors):
        if f.max() <= 0:
            continue
        a = np.clip(f / np.percentile(f[f > 0], 99), 0, 1)[..., None] * 0.92
        rgb = rgb * (1 - a) + np.asarray(matplotlib.colors.to_rgb(c))[None, None] * a
    return rgb


def _landscape(x, wells, tilt=0.0):
    y = 1.0 + tilt * (x - 5.0) ** 2
    for m, depth, width in wells:
        y = y - depth * np.exp(-((x - m) ** 2) / (2 * width ** 2))
    return y


def _example_case(res: Path):
    """Fragments of the example case: volumes, tags (1 = largest) and colours."""
    frag = pd.read_csv(res / "fig2_identifiability" / "fragments.csv")
    K = len(frag)
    tag = fragment_tags(frag.volume_cm3)
    col = [FRAG_COLORS[tag[k] - 1] for k in range(K)]
    return frag, K, tag, col


def fig1(res: Path, out: Path) -> list[str]:
    """Figure 1, the question: (a) the setting on one S1 test case, (b, c) why a calibrated local bound can be
    confidently wrong and what evidence across views adds (schematic objective, numbers from the S1 results), (d) the
    loop studied and the three research questions. Sources: cache/fig1_overview (meshes; results/fig1_overview),
    cache/fig_method and cache/fig2_identifiability (measured images, fragment footprints at the logged estimates;
    results/fig_method, results/fig2_identifiability), results/m7_failure_detection (S1 gross rate, share of gross
    failures with bounds <= 2 mm), results/m7_stop_rules (S1 false stops, pooled over policies)."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    frag, K, tag, col = _example_case(res)
    meshes = np.load(Path("cache/fig1_overview") / f"{EXAMPLE_CASE}_meshes.npz")
    z = np.load(Path("cache/fig_method") / f"{EXAMPLE_CASE}_{EXAMPLE_POLICY}.npz")
    foot_ap = np.load(Path("cache/fig2_identifiability") / f"{EXAMPLE_CASE}_ap_footprints.npy")
    fm = json.loads((res / "fig_method" / "summary.json").read_text(encoding="utf-8"))
    fd = json.loads((res / "m7_failure_detection" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]
    sr = json.loads((res / "m7_stop_rules" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]["rules"]
    gross, conf = fd["gross_rate"], fd["confident_failures"]["fraction_of_gross"]
    f_loc, f_stab = sr["local"]["pooled"]["false_share"], sr["stable"]["pooled"]["false_share"]

    fig = plt.figure(figsize=(7.16, 3.75))
    T = fig.transFigure

    def title(x, y, t, sub=None):
        fig.text(x, y, t, fontsize=7.4, fontweight="bold", color=INK, ha="left", va="bottom")
        if sub:
            fig.text(x, y - 0.008, sub, fontsize=6.2, color=INK2, ha="left", va="top", linespacing=1.2)

    def arrow(p, q, conn="arc3", color=INK2, lw=0.9, ms=8, style="-|>"):
        fig.patches.append(FancyArrowPatch(p, q, transform=T, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                           connectionstyle=conn, shrinkA=0, shrinkB=0))

    top = 0.955
    # (a) the setting: segmented CT, the shots acquired so far, the open decision
    title(0.005, top, "(a) Stop, or acquire another view?", "after every C-arm shot, all fragments are\nregistered to all acquired views")
    ax = fig.add_axes([-0.05, 0.5, 0.27, 0.4], projection="3d")
    parts = [(meshes["static_v"], meshes["static_f"], STATIC_BONE)] + [(meshes[f"frag{k}_v"], meshes[f"frag{k}_f"], col[k]) for k in range(K)]
    _shaded_mesh(ax, parts)
    ax.view_init(elev=8, azim=-90)
    ax.set_axis_off()
    fig.text(0.205, 0.72, f"CT segmented\ninto {K} moving\nfragments and\nstatic bone", fontsize=5.9, color=INK2, va="center", linespacing=1.2)
    tw = 0.079
    th = tw * 7.16 / 3.75
    xs = [0.012, 0.106, 0.200]
    yb = 0.405
    a1 = _thumb(fig, [xs[0], yb, tw, th], z["measured_ap"])
    _outlines(a1, foot_ap, col, lw=0.55)
    a2 = _thumb(fig, [xs[1], yb, tw, th], z["measured_v2"])
    _outlines(a2, z["footprints_v2"], col, lw=0.55)
    a3 = fig.add_axes([xs[2], yb, tw, th])
    a3.set_xticks([])
    a3.set_yticks([])
    a3.grid(False)
    a3.set_facecolor("#f6f5f1")
    for sp in a3.spines.values():
        sp.set_color(INK2)
        sp.set_linestyle((0, (2, 2)))
        sp.set_linewidth(0.7)
    a3.text(0.5, 0.5, "?", transform=a3.transAxes, fontsize=15, color=INK2, ha="center", va="center", fontweight="bold")
    v2 = fm["views"][1]
    shot2 = f"shot 2: {v2[0]:+.0f}$^\\circ$/{v2[1]:+.0f}$^\\circ$".replace("-", "−")  # true minus signs
    for x0, t in zip(xs, ["shot 1: AP", shot2, "next view?"]):
        fig.text(x0 + tw / 2, yb - 0.012, t, fontsize=5.7, color=INK2, ha="center", va="top")
    for i in range(2):
        arrow((xs[i] + tw + 0.004, yb + th / 2), (xs[i + 1] - 0.004, yb + th / 2), ms=6, lw=0.7)

    # (b) a confidently wrong bound: the objective along one fragment's pose (schematic)
    x = np.linspace(-4.5, 14.5, 600)
    w1 = [(0.0, 0.9, 1.5), (8.0, 0.82, 1.25)]
    w2 = [(0.0, 1.0, 1.3), (11.2, 0.42, 1.35)]
    y1, y2 = _landscape(x, w1, 0.0012), _landscape(x, w2, 0.0012)
    xa, xb, xb2, half = 0.3, 8.0, 11.2, 1.6
    floor = -0.32

    def landscape_axes(rect):
        ax = fig.add_axes(rect)
        ax.set_xlim(-4.5, 14.5)
        ax.set_ylim(floor - 0.2, 1.33)
        ax.axis("off")
        ax.axvline(0.0, ymin=0.06, ymax=0.97, color=INK, lw=0.8, ls=(0, (2.5, 2)))
        ax.text(0.0, 1.31, "truth", fontsize=5.8, color=INK, ha="center", va="bottom")
        ax.annotate("", xy=(14.5, floor - 0.13), xytext=(-4.5, floor - 0.13), arrowprops=dict(arrowstyle="-|>", color=BASE, lw=0.7))
        ax.text(14.4, floor - 0.19, "pose of one fragment", fontsize=5.6, color=MUTED, ha="right", va="top")
        return ax

    def bound_bar(ax, xc, color, y=floor, filled=True):
        ax.plot([xc - half, xc + half], [y, y], color=color, lw=3.2, solid_capstyle="butt", alpha=0.35)
        ax.plot([xc - half, xc - half], [y - 0.05, y + 0.05], color=color, lw=0.9)
        ax.plot([xc + half, xc + half], [y - 0.05, y + 0.05], color=color, lw=0.9)
        ax.plot([xc], [y], marker="o", ms=3.4, mfc=color if filled else "white", mec=color, mew=0.9)

    title(0.345, top, "(b) Confidently wrong bounds",
          "objective along one fragment's pose (schematic):\nthe bound reflects the curvature at the estimate")
    ax = landscape_axes([0.345, 0.43, 0.30, 0.38])
    ax.fill_between(x, y1, floor + 0.08, color="#f2f1ec", lw=0)
    ax.plot(x, y1, color=INK2, lw=1.3)
    for xc, c in ((xa, OK_COLOR), (xb, BAD_COLOR)):
        ax.plot([xc], [float(np.interp(xc, x, y1))], marker="o", ms=4.6, mfc=c, mec="white", mew=0.8, zorder=5)
        bound_bar(ax, xc, c)
    ax.text(1.9, 0.3, "true basin:\nerror within\nthe bound", fontsize=5.7, color=OK_COLOR, ha="left", va="center", linespacing=1.15)
    ax.text(xb + 1.9, 0.45, "wrong basin:\nbound as tight,\nerror far larger", fontsize=5.7, color=BAD_COLOR, ha="left", va="center", linespacing=1.15)
    ax.annotate("", xy=(xb, floor + 0.17), xytext=(0.0, floor + 0.17), arrowprops=dict(arrowstyle="<|-|>", color=BAD_COLOR, lw=0.8, mutation_scale=6))
    ax.text(xb / 2, floor + 0.21, "error", fontsize=5.7, color=BAD_COLOR, ha="center", va="bottom")
    ax.text(xb + half + 0.35, floor, "95% bound", fontsize=5.4, color=MUTED, ha="left", va="center")
    fig.text(0.345, 0.385, f"S1: {pct_txt(gross)} of fragment registrations failed by >5 mm,\n"
             f"{pct_txt(conf)} of these with a bound of at most 2 mm", fontsize=6.0, color=INK, va="top", linespacing=1.25)

    # (c) evidence across views: the same objective after one more view
    title(0.685, top, "(c) Evidence across views",
          "the same objective after one more view:\nthe truth stays, a wrong basin rarely does")
    ax = landscape_axes([0.685, 0.43, 0.30, 0.38])
    ax.plot(x, y1, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.fill_between(x, y2, floor + 0.08, color="#f2f1ec", lw=0)
    ax.plot(x, y2, color=INK2, lw=1.3)
    ax.text(5.2, 1.06, "before", fontsize=5.4, color=MUTED, ha="center")
    ax.plot([xa - 0.1], [float(np.interp(xa - 0.1, x, y2))], marker="o", ms=4.6, mfc=OK_COLOR, mec="white", mew=0.8, zorder=5)
    ax.plot([xb2], [float(np.interp(xb2, x, y2))], marker="o", ms=4.6, mfc=BAD_COLOR, mec="white", mew=0.8, zorder=5)
    bound_bar(ax, xa - 0.1, OK_COLOR)
    bound_bar(ax, xb2, BAD_COLOR)
    ax.plot([xb], [floor + 0.17], marker="o", ms=3.4, mfc="white", mec=BAD_COLOR, mew=0.9)
    ax.annotate("", xy=(xb2 - 0.15, floor + 0.17), xytext=(xb + 0.2, floor + 0.17),
                arrowprops=dict(arrowstyle="-|>", color=BAD_COLOR, lw=0.9, mutation_scale=7))
    ax.text((xb + xb2) / 2, floor + 0.21, "shift", fontsize=5.6, color=BAD_COLOR, ha="center", va="bottom")
    ax.text(1.9, 0.3, "stable:\nshift within\nthe bound", fontsize=5.7, color=OK_COLOR, ha="left", va="center", linespacing=1.15)
    ax.text(12.4, 0.03, "unstable:\nshift beyond\nthe bound", fontsize=5.7, color=BAD_COLOR, ha="center", va="bottom", linespacing=1.15)
    fig.text(0.685, 0.385, f"S1: requiring stability cut false stops at 2 mm from\n{pct_txt(f_loc)} to {pct_txt(f_stab)}; "
             "an error shared by all views shifts\nevery view's objective alike and can pass the check", fontsize=6.0, color=INK, va="top",
             linespacing=1.25)

    # (d) the loop studied and the three questions
    title(0.005, 0.255, "(d) The loop studied, and three questions")
    ybox, hbox = 0.105, 0.105

    def box(x0, x1, y0, h, text, q=None, ec=BASE, bold=False):
        fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle="round,pad=0.003,rounding_size=0.01", transform=T,
                                          fc="white", ec=ec, lw=0.9))
        fig.text((x0 + x1) / 2, y0 + h / 2, text, fontsize=6.0, color=INK, ha="center", va="center", linespacing=1.18,
                 fontweight="bold" if bold else "normal")
        if q is not None:
            cx, cy = x1 - 0.002, y0 + h + 0.004
            fig.patches.append(Circle((cx, cy), 0.0145, transform=T, fc=Q_COLORS[q], ec="white", lw=0.8, zorder=5))
            fig.text(cx, cy, f"Q{q + 1}", fontsize=5.4, color="white", fontweight="bold", ha="center", va="center", zorder=6)

    B = {"shot": (0.008, 0.085), "reg": (0.107, 0.228), "bound": (0.25, 0.39), "stable": (0.412, 0.512), "stop": (0.55, 0.645)}
    box(*B["shot"], ybox, hbox, "C-arm shot\n(AP first)")
    box(*B["reg"], ybox, hbox, "register all\nfragments to\nall views")
    box(*B["bound"], ybox, hbox, "calibrated 95%\nbound $\\leq\\delta$; no\nflagged fragment", q=0)
    box(*B["stable"], ybox, hbox, "stable: no\nfragment moved\nbeyond its bound", q=1)
    box(*B["stop"], ybox, hbox, "stop with the\nfragment poses\nand bounds", ec=OK_COLOR, bold=False)
    yp, hp = 0.012, 0.062
    box(B["reg"][0], B["bound"][1], yp, hp, "plan the next view: minimise the worst\nfragment's predicted error over the candidates", q=2)
    ym = ybox + hbox / 2
    for a, b in (("shot", "reg"), ("reg", "bound"), ("bound", "stable"), ("stable", "stop")):
        arrow((B[a][1] + 0.003, ym), (B[b][0] - 0.003, ym), ms=7)
    fig.text((B["stable"][1] + B["stop"][0]) / 2, ym + 0.008, "yes", fontsize=5.6, color=INK2, ha="center", va="bottom")
    xb_ = (B["bound"][0] + B["bound"][1]) / 2
    arrow((xb_, ybox - 0.003), (xb_, yp + hp + 0.003), ms=7)
    fig.text(xb_ + 0.005, (ybox + yp + hp) / 2, "no", fontsize=5.6, color=INK2, ha="left", va="center")
    xs_ = (B["stable"][0] + B["stable"][1]) / 2
    fig.lines.append(plt.Line2D([xs_, xs_], [ybox - 0.003, yp + hp / 2], transform=T, color=INK2, lw=0.9))
    arrow((xs_, yp + hp / 2), (B["bound"][1] + 0.003, yp + hp / 2), ms=7)
    fig.text(xs_ + 0.005, (ybox + yp + hp / 2) / 2 + 0.006, "no", fontsize=5.6, color=INK2, ha="left", va="center")
    xs0 = (B["shot"][0] + B["shot"][1]) / 2
    fig.lines.append(plt.Line2D([B["reg"][0] - 0.003, xs0], [yp + hp / 2, yp + hp / 2], transform=T, color=INK2, lw=0.9))
    arrow((xs0, yp + hp / 2), (xs0, ybox - 0.003), ms=7)
    fig.text(xs0 - 0.006, (ybox + yp + hp / 2) / 2, "next\nshot", fontsize=5.4, color=INK2, ha="right", va="center", linespacing=1.1)

    qs = [("Are the calibrated bounds reliable?", "coverage, and how often registrations fail grossly"),
          ("How does the certificate fail, and what reveals it?", "wrong basins, run-time evidence, stop rules"),
          ("Does choosing the views help?", "shots to a certificate and to a true 2 mm error")]
    for i, (q, s) in enumerate(qs):
        y0 = 0.2 - i * 0.075
        fig.patches.append(Circle((0.688, y0), 0.0145, transform=T, fc=Q_COLORS[i], ec="white", lw=0.8))
        fig.text(0.688, y0, f"Q{i + 1}", fontsize=5.4, color="white", fontweight="bold", ha="center", va="center")
        fig.text(0.708, y0 + 0.011, q, fontsize=6.3, color=INK, fontweight="bold", va="center")
        fig.text(0.708, y0 - 0.013, s, fontsize=5.8, color=INK2, va="center")
    fig.lines.append(plt.Line2D([0.005, 0.995], [0.3, 0.3], transform=T, color=GRID, lw=0.6))
    return save(fig, out, "fig1_concept")


def fig2(res: Path, out: Path) -> list[str]:
    """Figure 2, the method on one S1 test case (the case of figure 1): (a) segmented CT, (b) multi-body image
    formation, (c) registration of the AP shot, (d) rendered derivatives and the covariance, (e) predicted value of
    every candidate second view, (f) predicted per-fragment bounds after the second view, (g) the certificate along
    the case's logged minimax trajectory. Sources: cache/fig1_overview (meshes), cache/fig_method (decomposition,
    Jacobian; results/fig_method), cache/fig2_identifiability (AP image and footprints) and
    results/fig2_identifiability (candidates.csv, fragments.csv, summary.json), results/m7_s1/per_shot.csv (the
    logged trajectory: bounds, true errors, shifts, flags)."""
    from matplotlib.patches import Rectangle

    frag, K, tag, col = _example_case(res)
    order = sorted(range(K), key=lambda k: tag[k])
    s2 = json.loads((res / "fig2_identifiability" / "summary.json").read_text(encoding="utf-8"))
    cand = pd.read_csv(res / "fig2_identifiability" / "candidates.csv")
    meshes = np.load(Path("cache/fig1_overview") / f"{EXAMPLE_CASE}_meshes.npz")
    z = np.load(Path("cache/fig_method") / f"{EXAMPLE_CASE}_{EXAMPLE_POLICY}.npz")
    fm = json.loads((res / "fig_method" / "summary.json").read_text(encoding="utf-8"))
    img = np.load(Path("cache/fig2_identifiability") / f"{EXAMPLE_CASE}_ap_measured.npy")
    foot = np.load(Path("cache/fig2_identifiability") / f"{EXAMPLE_CASE}_ap_footprints.npy")
    d = pd.read_csv(res / "m7_s1" / "per_shot.csv")
    tr = d[(d.case == EXAMPLE_CASE) & (d.policy == EXAMPLE_POLICY)].sort_values("shot")

    fig = plt.figure(figsize=(7.16, 5.0))
    T = fig.transFigure
    ar = 7.16 / 5.0

    def title(x, y, t, sub=None):
        fig.text(x, y, t, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="bottom")
        if sub:
            fig.text(x, y - 0.007, sub, fontsize=6.1, color=INK2, ha="left", va="top", linespacing=1.2)

    top, mid = 0.965, 0.49
    # (a) segmented CT
    title(0.005, top, "(a) Segmented CT", "moving fragments and static bone\n(posterior view, as the images)")
    ax = fig.add_axes([-0.035, 0.625, 0.235, 0.29], projection="3d")
    parts = [(meshes["static_v"], meshes["static_f"], STATIC_BONE)] + [(meshes[f"frag{k}_v"], meshes[f"frag{k}_f"], col[k]) for k in range(K)]
    _shaded_mesh(ax, parts)
    ax.view_init(elev=8, azim=-90)
    ax.set_axis_off()
    items = [(col[k], f"F{tag[k]} {frag.volume_cm3[k]:.0f} cm$^3$") for k in order] + [(STATIC_BONE, "static")]
    for i, (c, t) in enumerate(items):
        x0, y0 = 0.012 + (i // 3) * 0.092, 0.615 - (i % 3) * 0.029
        fig.patches.append(Rectangle((x0, y0), 0.012, 0.017, transform=T, fc=c, ec="none"))
        fig.text(x0 + 0.017, y0 + 0.0085, t, fontsize=5.8, color=INK, va="center")

    # (b) multi-body image formation
    title(0.232, top, "(b) Multi-body image formation",
          "the DRR is linear in the volumes: each fragment\nis rendered with its own moved camera")
    tw = 0.078
    th = tw * ar
    yb = 0.725
    xs = [0.235, 0.335, 0.435]
    _thumb(fig, [xs[0], yb, tw, th], z["background_ap"])
    _thumb(fig, [xs[1], yb, tw, th], np.clip(_colour_composite(z["fragments_ap"], col), 0, 1))
    _thumb(fig, [xs[2], yb, tw, th], z["background_ap"] + z["fragments_ap"].sum(0))
    for xo, s in ((xs[0] + tw + 0.011, "+"), (xs[1] + tw + 0.011, "=")):
        fig.text(xo, yb + th / 2, s, fontsize=11, color=INK2, ha="center", va="center")
    labels = ["background\n$\\mathcal{P}(\\mu_0;\\,C_v)$", "fragments\n$\\mathcal{P}(\\mu_k;\\,T_k^{-1}C_v)$", "DRR $x_v(\\xi)$\nat the estimate"]
    for x0, t in zip(xs, labels):
        fig.text(x0 + tw / 2, yb - 0.01, t, fontsize=5.8, color=INK2, ha="center", va="top", linespacing=1.25)

    # (c) registration of the AP shot
    title(0.535, top, "(c) Registration", "to all acquired views\n(gmNCC, tempered MAP)")
    w = 0.15
    ax = _thumb(fig, [0.537, 0.595, w, w * ar], img)
    _outlines(ax, foot, col, tags=tag, lw=0.8, fs=5.6)
    fig.text(0.537 + w / 2, 0.587, "AP shot (measured); outlines:\nfragments at the estimate", fontsize=5.7, color=INK2, ha="center", va="top",
             linespacing=1.2)

    # (d) rendered derivatives -> covariance
    title(0.715, top, "(d) Rendered derivatives", "fragment F1 in the AP view: one translation\nin the image plane, one in depth")
    J = z["jacobian_ap"]
    big = int(fm["jacobian_fragment"])
    f1 = z["fragments_ap"][big]
    rr, cc = np.nonzero(f1 > 0.05 * f1.max())
    side = int(min(max(rr.max() - rr.min(), cc.max() - cc.min()) + 10, min(f1.shape)))
    r0 = int(np.clip((rr.min() + rr.max()) // 2 - side // 2, 0, f1.shape[0] - side))
    c0 = int(np.clip((cc.min() + cc.max()) // 2 - side // 2, 0, f1.shape[1] - side))
    crop = (slice(r0, r0 + side), slice(c0, c0 + side))
    vmax = float(np.percentile(np.abs(J[3][crop]), 99.5))
    tw2 = 0.1
    for i, (ci, lab) in enumerate(((3, "$\\partial x/\\partial t_x$ (in plane)"), (4, "$\\partial x/\\partial t_y$ (depth)"))):
        x0 = 0.717 + i * (tw2 + 0.03)
        _thumb(fig, [x0, 0.722, tw2, tw2 * ar], J[ci][crop], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        fig.text(x0 + tw2 / 2, 0.714, lab, fontsize=5.8, color=INK2, ha="center", va="top")
    fig.text(0.717, 0.677, f"same colour scale: depth carries {100 * fm['depth_over_inplane_translation_energy']:.1f}%\n"
             "of the in-plane signal (sum of squares)", fontsize=5.8, color=INK, va="top", linespacing=1.2)
    fig.text(0.717, 0.628, "$J_v\\rightarrow$ Hessian $H$, gradient covariance $V$\n"
             "$\\Sigma_\\alpha=G^{-1}(\\alpha V/\\tau^{2}+P)\\,G^{-1}$,  $G=H/\\tau+P$\n"
             "95% bounds: sample $\\xi\\sim\\mathcal{N}(\\hat\\xi,\\Sigma_\\alpha)$", fontsize=5.9, color=INK, va="top", linespacing=1.5)
    fig.lines.append(plt.Line2D([0.005, 0.995], [0.535, 0.535], transform=T, color=GRID, lw=0.6))

    # (e) predicted value of every candidate second view
    title(0.005, mid, "(e) Plan the next view", "predicted worst-fragment 95% bound (mm)\nafter AP plus each candidate view")
    ax = fig.add_axes([0.05, 0.075, 0.185, 0.185 * ar])
    ax.grid(False)
    H = np.full((19, 19), np.nan)
    for r in cand.itertuples():
        H[int(round((r.angular + 45) / 5)), int(round((r.orbital + 45) / 5))] = r.case_bound
    im = ax.imshow(H, origin="lower", extent=[-47.5, 47.5, -47.5, 47.5], cmap=BLUES, vmin=float(np.nanmin(H)),
                   vmax=float(np.nanpercentile(H, 95)), interpolation="nearest")
    ch = s2["choices"]
    marks = [("minimax", "*", 8.5, SLOT["minimax"], "minimax"), ("fixed", "o", 4.5, SLOT["fixed"], "protocol (inlet)"),
             ("max_angle", "D", 4, SLOT["max_angle"], "max separation"), ("dopt", "^", 4.5, INK2, "D-/A-optimal")]
    for p, m, ms, c, lab in marks:
        ax.plot(*ch[p], marker=m, ms=ms, mfc=c, mec="white", mew=0.7, ls="none", label=lab, zorder=4, clip_on=False)
    ax.plot(0, 0, marker="s", ms=3.8, mfc="white", mec=INK2, mew=0.6, ls="none", label="AP (acquired)")
    ax.set_xticks([-45, 0, 45])
    ax.set_yticks([-45, 0, 45])
    ax.tick_params(labelsize=5.8)
    ax.set_xlabel("orbital (deg, + LAO)", fontsize=6, labelpad=1)
    ax.set_ylabel("angular (deg, + cranial)", fontsize=6, labelpad=0)
    cax = fig.add_axes([0.242, 0.075, 0.007, 0.185 * ar])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, fontsize=5.5, handletextpad=0.2, columnspacing=0.6,
              labelspacing=0.4, borderaxespad=0)

    # (f) predicted per-fragment bounds after the second view
    title(0.37, mid, "(f) Per-fragment bounds", "predicted after the second view (mm)")
    ax = fig.add_axes([0.405, 0.075, 0.18, 0.3])
    xk = np.arange(K)
    groups = [("bound_after_ap", "AP only", BASE), ("bound_after_fixed", "+ inlet", SLOT["fixed"]), ("bound_after_minimax", "+ minimax view", SLOT["minimax"])]
    wd = 0.26
    for i, (c, lab, colr) in enumerate(groups):
        ax.bar(xk + (i - 1) * wd, frag[c].to_numpy()[order], width=wd * 0.92, color=colr, edgecolor="white", linewidth=0.4, label=lab)
    ax.axhline(2.0, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "$\\delta$=2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_ylim(0.3, 30)
    ax.set_xticks(xk)
    ax.set_xticklabels([f"F{tag[k]}" for k in order], fontsize=6)
    ax.tick_params(labelsize=5.8)
    ax.set_xlim(-0.6, K - 0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.6, handlelength=1.0, columnspacing=0.7, handletextpad=0.3,
              borderaxespad=0.2)

    # (g) the certificate along the logged trajectory
    title(0.635, mid, "(g) Certificate along the planned trajectory",
          "logged S1 run of this case: 95% bounds by shot (colours:\nfragments; black: case bound; dotted: true worst error)")
    ax = fig.add_axes([0.672, 0.075, 0.318, 0.3])
    shots = tr.shot.to_numpy()
    B = np.array([json.loads(b) for b in tr.bound])
    E = np.array([json.loads(b) for b in tr.true_mtre])
    S = [json.loads(s) if isinstance(s, str) and s.startswith("[") else None for s in tr.shift_from_previous]
    fl = [json.loads(f) if isinstance(f, str) else [] for f in tr.flagged]
    cbd = tr.case_bound.to_numpy()
    for k in order:
        ax.plot(shots, B[:, k], color=col[k], lw=0.9, marker="o", ms=2.4, mec="white", mew=0.4, zorder=3)
    ax.plot(shots, cbd, color=INK, lw=1.6, zorder=4)
    ax.plot(shots, E.max(1), color=MUTED, lw=0.9, ls=(0, (1.2, 1.4)), zorder=2)
    ax.axhline(2.0, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "$\\delta$=2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_ylim(0.2, 90)
    ax.set_xticks(shots)
    ax.set_xlabel("shot", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5.8)
    ax.set_xlim(shots.min() - 0.3, shots.max() + 0.3)
    s_flag = [i for i, f_ in enumerate(fl) if f_]
    for i in s_flag:
        for k in fl[i]:
            ax.plot(shots[i], B[i, k], marker="x", ms=5, mew=1.1, color=BAD_COLOR, zorder=6)
    if s_flag:
        i0, k0 = s_flag[0], fl[s_flag[0]][0]
        ax.annotate(f"F{tag[k0]} flagged (ambiguous):\nno certificate", (shots[i0], B[i0, k0]), xytext=(9, 7), textcoords="offset points",
                    fontsize=5.6, color=BAD_COLOR, va="bottom", linespacing=1.1)
    loc = [i for i, (cb_, f_) in enumerate(zip(cbd, fl)) if cb_ <= 2.0 and not f_]
    stab = [i for i in loc if S[i] is not None and all(sh <= b for sh, b in zip(S[i], B[i]))]
    if loc:
        i = loc[0]
        ax.plot(shots[i], cbd[i], marker="o", ms=5.5, mfc="white", mec=INK, mew=1.0, zorder=7)
        uns = [k for k in range(K) if S[i] is not None and S[i][k] > B[i, k]]
        txt = f"local rule certifies (case bound {cbd[i]:.2f} mm)"
        if uns:
            k = uns[0]
            ax.plot(shots[i], B[i, k], marker="o", ms=6.5, mfc="none", mec=BAD_COLOR, mew=1.0, zorder=7)
            txt += f";\nbut F{tag[k]} moved {S[i][k]:.2f} mm, beyond its\nbound of {B[i, k]:.2f} mm: the stable rule waits"
        ax.annotate(txt, (shots[i], cbd[i]), xytext=(shots[i] - 0.15, 9.0), textcoords="data", fontsize=5.6, color=INK, ha="left",
                    va="bottom", linespacing=1.15, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    if stab:
        i = stab[0]
        ax.plot(shots[i], cbd[i], marker="*", ms=8.5, mfc=OK_COLOR, mec="white", mew=0.6, zorder=8)
        ax.annotate(f"stable rule certifies\n(true worst error {E[i].max():.2f} mm)", (shots[i], cbd[i]), xytext=(shots[i] + 0.3, 3.3),
                    textcoords="data", fontsize=5.6, color=OK_COLOR, ha="left", va="bottom", linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color=OK_COLOR, lw=0.5))
    return save(fig, out, "fig2_method")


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
    segs = [("n_correct", "correct", INK2), ("n_false_t_to_gross", "false, 2\u20135 mm", "#f4a582"),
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


def graphical_abstract(res: Path, out: Path, data_images: bool = True, name: str = "graphical_abstract", dpi: int = 400,
                       exts: tuple = ("pdf", "png")) -> list[str]:
    """Medical Image Analysis graphical abstract (13 cm wide, >= 1328 px; question banner and conclusion strip; drawn by this plotting code, no AI image
    tool). (a) the setting and the loop on the case of figures 1-2, (b) why a calibrated local bound can be confidently
    wrong (schematic) with the S1 failure numbers, (c) S1 results: false stops without and with the stability check,
    and certification vs true accuracy by shot for minimax and the clinical protocol. Sources: cache/fig1_overview,
    cache/fig2_identifiability (case images; results/fig1_overview, results/fig2_identifiability),
    results/m7_failure_detection, results/m7_stop_rules, results/m7_robustness, results/m7_analysis.
    data_images=False draws a C-arm schematic instead of the case's CT and fluoroscopy shot, so the figure holds no
    image derived from the datasets (the repository README, `readme_overview`)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    if data_images:
        frag, K, tag, col = _example_case(res)
        meshes = np.load(Path("cache/fig1_overview") / f"{EXAMPLE_CASE}_meshes.npz")
        img = np.load(Path("cache/fig2_identifiability") / f"{EXAMPLE_CASE}_ap_measured.npy")
        foot = np.load(Path("cache/fig2_identifiability") / f"{EXAMPLE_CASE}_ap_footprints.npy")
    fd = json.loads((res / "m7_failure_detection" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]
    sr = json.loads((res / "m7_stop_rules" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]["rules"]
    rb = json.loads((res / "m7_robustness" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]
    n_cases = json.loads((res / "m7_analysis" / "summary.json").read_text(encoding="utf-8"))["m7_s1"]["n_cases"]
    gross, conf = fd["gross_rate"], fd["confident_failures"]["fraction_of_gross"]
    auc_shift = fd["confident_stratum"]["signals"]["shift"]["auc"]
    auc_bound = fd["confident_stratum"]["signals"]["local_bound"]["auc"]
    loc, stab = sr["local"]["pooled"], sr["stable"]["pooled"]
    H = int(rb["horizon"])

    # 13 cm wide; question banner, the three panels (5 cm, as before) and the conclusion strip
    hb, hp, hc = 0.85, 5.0, 1.0
    full = plt.figure(figsize=(13 / 2.54, (hb + hp + hc) / 2.54))
    top, fig, bot = full.subfigures(3, 1, height_ratios=[hb, hp, hc])
    T = fig.transSubfigure
    FS, FT = 5.2, 6.2  # body and title font sizes at the printed 13 cm width
    AR = 13 / 5

    def title(x, y, t):
        fig.text(x, y, t, fontsize=FT, fontweight="bold", color=INK, ha="left", va="top")

    def arrow(p, q, color=INK2, ms=5, lw=0.6, conn="arc3"):
        fig.add_artist(FancyArrowPatch(p, q, transform=T, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                           connectionstyle=conn, shrinkA=0, shrinkB=0))

    def chip(x0, x1, y0, h, text, ec):
        fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle="round,pad=0.003,rounding_size=0.012", transform=T,
                                          fc="white", ec=ec, lw=0.7))
        fig.text((x0 + x1) / 2, y0 + h / 2, text, fontsize=FS, color=INK, ha="center", va="center", linespacing=1.05)

    # ---- (a) the setting and the loop
    title(0.01, 0.975, "Closed-loop registration")
    if data_images:
        ax = fig.add_axes([-0.035, 0.38, 0.215, 0.53], projection="3d")
        parts = [(meshes["static_v"], meshes["static_f"], STATIC_BONE)] + [(meshes[f"frag{k}_v"], meshes[f"frag{k}_f"], col[k]) for k in range(K)]
        _shaded_mesh(ax, parts)
        ax.view_init(elev=8, azim=-90)
        ax.set_axis_off()
        fig.text(0.072, 0.405, f"CT, {K} fragments", fontsize=FS, color=INK2, ha="center", va="top")
        tw = 0.115
        a = _thumb(fig, [0.205, 0.44, tw, tw * AR], img)
        _outlines(a, foot, col, lw=0.4)
        fig.text(0.205 + tw / 2, 0.405, "shot + estimate", fontsize=FS, color=INK2, ha="center", va="top")
        arrow((0.165, 0.62), (0.2, 0.62))
    else:
        _carm_schematic(fig.add_axes([0.02, 0.405, 0.31, 0.53]), FS)
        fig.text(0.175, 0.385, "segmented fragments, one C-arm view at a time", fontsize=FS - 0.3, color=INK2,
                 ha="center", va="top")
    y0, h = 0.13, 0.13
    xs = [(0.01, 0.083, "register", BASE), (0.1, 0.19, "95% bound\n+ flags", SLOT["minimax"]),
          (0.207, 0.268, "stable?", SLOT["minimax"]), (0.297, 0.348, "stop", OK_COLOR)]
    for x0, x1, t, ec in xs:
        chip(x0, x1, y0, h, t, ec)
    for (_, a1, _, _), (b0, _, _, _) in zip(xs[:-1], xs[1:]):
        arrow((a1 + 0.003, y0 + h / 2), (b0 - 0.003, y0 + h / 2))
    fig.text((xs[2][1] + xs[3][0]) / 2, y0 + h + 0.005, "yes", fontsize=FS - 0.4, color=INK2, ha="center", va="bottom")
    arrow(((xs[2][0] + xs[2][1]) / 2, y0 - 0.005), ((xs[0][0] + xs[0][1]) / 2, y0 - 0.005), conn="arc3,rad=-0.35")
    fig.text(0.145, 0.0, "no: plan the next view", fontsize=FS - 0.3, color=INK2, ha="center", va="bottom")

    # ---- (b) confidently wrong bounds (schematic) and the S1 numbers
    fig.add_artist(plt.Line2D([0.362, 0.362], [0.03, 0.96], transform=T, color=GRID, lw=0.5))
    title(0.375, 0.975, "Tight bounds can be wrong")
    ax = fig.add_axes([0.372, 0.43, 0.275, 0.43])
    x = np.linspace(-4.5, 14.5, 400)
    y = _landscape(x, [(0.0, 0.9, 1.5), (8.0, 0.82, 1.25)], 0.0012)
    ax.set_xlim(-4.5, 14.5)
    ax.set_ylim(-0.72, 1.32)
    ax.axis("off")
    ax.fill_between(x, y, -0.2, color="#f2f1ec", lw=0)
    ax.plot(x, y, color=INK2, lw=0.9)
    ax.axvline(0, ymin=0.25, ymax=0.95, color=INK, lw=0.6, ls=(0, (2.5, 2)))
    ax.text(0, 1.24, "truth", fontsize=FS, color=INK, ha="center", va="bottom")
    for xc, c, lab in ((0.3, OK_COLOR, "correct"), (8.0, BAD_COLOR, "wrong basin")):
        ax.plot([xc], [float(np.interp(xc, x, y))], marker="o", ms=3.4, mfc=c, mec="white", mew=0.6, zorder=5)
        ax.plot([xc - 1.4, xc + 1.4], [-0.36, -0.36], color=c, lw=2.4, alpha=0.35, solid_capstyle="butt")
        for xe in (xc - 1.4, xc + 1.4):
            ax.plot([xe, xe], [-0.42, -0.30], color=c, lw=0.6)
        ax.text(xc, -0.5, lab, fontsize=FS, color=c, ha="center", va="top")
    ax.text(14.5, -0.36, "bounds", fontsize=FS - 0.8, color=MUTED, ha="right", va="center")
    fig.text(0.375, 0.36, f"From the second view on,\n{pct_txt(gross)} of fragment registrations failed\nby >5 mm, {pct_txt(conf)} of them with a\nbound of at most 2 mm",
             fontsize=FS, color=INK, va="top", linespacing=1.15)
    fig.text(0.375, 0.03, f"Shift between views flags them\n(AUC {auc_shift:.2f}; bound {auc_bound:.2f})", fontsize=FS, color=OK_COLOR,
             va="bottom", linespacing=1.15, fontweight="bold")

    # ---- (c) results on held-out cases
    fig.add_artist(plt.Line2D([0.66, 0.66], [0.03, 0.96], transform=T, color=GRID, lw=0.5))
    title(0.672, 0.975, f"What helps ({n_cases} held-out CTs)")
    fig.text(0.672, 0.835, "false 2 mm stops", fontsize=FS, color=INK, va="top")
    ax = fig.add_axes([0.672, 0.28, 0.135, 0.42])
    vals = [(loc["false_share"], BASE), (stab["false_share"], SLOT["minimax"])]
    ax.bar([0, 1], [v[0] for v in vals], width=0.66, color=[v[1] for v in vals])
    for i, (v, _) in enumerate(vals):
        ax.text(i, v + 0.01, f"{100 * v:.0f}%", fontsize=FS + 0.8, color=INK, ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 0.3)
    ax.set_xlim(-0.6, 1.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["no\ncheck", "stability\ncheck"], fontsize=FS - 0.4, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=1.5)
    fig.text(0.835, 0.835, "cases (%) by shot", fontsize=FS, color=INK, va="top")
    ax2 = fig.add_axes([0.862, 0.28, 0.128, 0.42])
    shots = np.arange(1, H + 1)
    cv = rb["curves"]
    for p in ("minimax", "fixed"):
        ax2.plot(shots, np.asarray(cv["cert_local"][p][:H]) * 100, color=SLOT[p], lw=1.1, marker="o", ms=2.0, mec="white", mew=0.3)
        ax2.plot(shots, np.asarray(cv["true"][p][:H]) * 100, color=SLOT[p], lw=0.8, ls=(0, (2, 1.4)))
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 50, 100])
    ax2.set_xticks(shots)
    ax2.tick_params(labelsize=FS - 0.7, length=1.5, pad=1)
    ax2.set_xlabel("shot", fontsize=FS - 0.5, labelpad=0.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=SLOT["minimax"], lw=1.1), Line2D([], [], color=SLOT["fixed"], lw=1.1),
          Line2D([], [], color=INK2, lw=0.9), Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 1.4)))]
    ax2.legend(hs, ["minimax", "protocol", "certified", "true " + chr(0x2264) + " 2 mm"], loc="upper left", fontsize=FS - 0.9,
               frameon=False, handlelength=1.3, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.1)
    # takeaways under the two result charts
    fig.text(0.672, 0.0, "stability check:\nfewer false stops", fontsize=FS - 0.2, color=SLOT["minimax"], va="bottom", fontweight="bold")
    fig.text(0.85, 0.0, "planning: certified\nsooner, but not\naccurate sooner", fontsize=FS - 0.2, color=INK, va="bottom",
             fontweight="bold", linespacing=1.05)

    # question banner
    top.text(0.5, 0.78, "When can a multi-fragment 2D/3D registration be trusted?", fontsize=FT + 1.2, fontweight="bold", color=INK,
             ha="center", va="center")
    top.text(0.5, 0.26, "Pelvic fracture fluoroscopy: after every C-arm shot, stop with certified fragment poses or acquire another view",
             fontsize=FS, color=INK2, ha="center", va="center")
    top.add_artist(plt.Line2D([0.01, 0.99], [0.02, 0.02], transform=top.transSubfigure, color=GRID, lw=0.6))

    # conclusion strip
    bot.add_artist(FancyBboxPatch((0.01, 0.1), 0.98, 0.8, boxstyle="round,pad=0.004,rounding_size=0.05", transform=bot.transSubfigure,
                                  fc="#eaf2fc", ec=SLOT["minimax"], lw=0.7))
    bot.text(0.025, 0.5, "Conclusion:", fontsize=FS + 0.3, fontweight="bold", color=SLOT["minimax"], ha="left", va="center")
    bot.text(0.135, 0.5, "a calibrated local bound is necessary but not sufficient. Trust a multi-fragment registration when its bound is small,\n"
             "no competing pose was found and the estimate holds as views are added.\n"
             "Planning the views brings certification sooner, but not accuracy.",
             fontsize=FS, color=INK, ha="left", va="center", linespacing=1.25)
    paths = []
    for ext in exts:
        p = out / f"{name}.{ext}"
        full.savefig(p, dpi=dpi)  # 13 cm wide at 400 dpi = 2047 px
        paths.append(str(p))
    plt.close(full)
    return paths


def _carm_schematic(ax, fs: float) -> None:
    """C-arm around a patient whose fracture fragments are drawn as coloured shapes (no image from any dataset)."""
    from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, Polygon, Rectangle

    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.3, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Polygon([(0, -0.9), (-0.42, 0.88), (0.42, 0.88)], closed=True, fc=SLOT["minimax"], alpha=0.14, ec="none"))
    ax.add_patch(Rectangle((-1.1, -0.36), 2.2, 0.07, fc=BASE, ec="none"))  # table
    ax.add_patch(Ellipse((0, -0.1), 1.4, 0.48, fc="#f3f1ea", ec=INK2, lw=0.5))  # patient, supine
    shapes = [((-0.36, -0.1), 0.34, 0.2, 25), ((0.33, -0.08), 0.36, 0.18, -30), ((0.02, -0.17), 0.22, 0.1, 0), ((-0.08, 0.02), 0.14, 0.08, 40),
              ((0.16, 0.03), 0.12, 0.07, -20)]
    for (c, w, h, ang), colr in zip(shapes, FRAG_COLORS):
        ax.add_patch(Ellipse(c, w, h, angle=ang, fc=colr, ec="white", lw=0.4))
    ax.add_patch(Arc((0, 0.05), 2.1, 2.1, theta1=-125, theta2=125, lw=3.5, color="#b9b7ad"))  # C-arm
    ax.add_patch(Rectangle((-0.13, -1.06), 0.26, 0.16, fc=INK2, ec="none"))  # source, posterior
    ax.add_patch(Rectangle((-0.44, 0.88), 0.88, 0.1, fc=INK, ec="none"))  # detector, anterior
    ax.add_patch(FancyArrowPatch((0.9, -0.72), (0.9, 0.78), connectionstyle="arc3,rad=0.38", arrowstyle="<|-|>", mutation_scale=5,
                                 lw=0.6, color=SLOT["minimax"]))
    ax.text(1.27, 0.03, "next\nview?", fontsize=fs - 0.5, color=SLOT["minimax"], ha="left", va="center", linespacing=1.05)
    ax.text(0, -1.12, "X-ray source", fontsize=fs - 0.8, color=INK2, ha="center", va="top")
    ax.text(0, 1.01, "detector", fontsize=fs - 0.8, color=INK2, ha="center", va="bottom")


def readme_overview(res: Path, out: Path) -> list[str]:
    """The graphical abstract without images derived from the datasets, for the repository README."""
    return graphical_abstract(res, out, data_images=False, name="readme_overview", dpi=320, exts=("png",))


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8,
        "fig9": fig9, "graphical_abstract": graphical_abstract, "readme_overview": readme_overview}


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
