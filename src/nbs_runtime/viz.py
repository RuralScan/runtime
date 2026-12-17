"""Figures for the notebooks: recipes, inputs, the index (L, G, M, S), classes, sensitivity, the
project-risk flags, the opportunity space, the classes of its variables, priority and hotspots.

Needs matplotlib (optional dependency). Every function returns the figure and saves it when out_path
is given. Maps are drawn north-up on the grid's extent; grey means unknown.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import space as sp
from .grid import Grid
from .suitability import STATUS

GREY = "#d9d9d9"
STATUS_COLORS = {0: "#1F8A70", 1: "#C3CCD2", 2: "#8C8C8C", 3: "#E6A23C", 4: "#B23A48", 5: "#FFFFFF"}
# Blue for the space, so it is not read as a suitability score (green). Every pair of these colours stays
# apart for readers with red-green colour blindness; the legend and the area table carry the names.
SPACE_COLORS = {sp.IN: "#17639A", sp.OUT_CLASS: "#86B7E6", sp.OUT_SUITABILITY: "#E8E8E8", sp.OUT_RISK: "#C8423B",
                sp.UNKNOWN_SUITABILITY: "#8A8A8A", sp.UNKNOWN_RISK: "#EDA621", sp.OUTSIDE_AOI: "#FFFFFF"}
WARNING_COLORS = ["#17639A", "#EDA621", "#C2690F", "#763800"]      # 0, 1, 2, 3 or more warnings
# One hue from light to dark for none, low, medium and high. "Not assessed" is hatched as well as grey,
# because a mid grey alone is too close to the middle classes.
CONCERN_COLORS = ["#BFA9DB", "#9470C0", "#65399A", "#36125E"]
NOT_ASSESSED_COLOR, NOT_IN_SPACE_COLOR = "#D0D0D0", "#F2F2F2"


def _save(fig, out_path):
    if out_path is not None:
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
    return fig


def _map(ax, a, grid: Grid, title: str, cmap="YlGn", vmin=None, vmax=None, label="", boundary=None):
    import matplotlib.pyplot as plt

    cm = plt.get_cmap(cmap).with_extremes(bad=GREY)
    im = ax.imshow(np.ma.masked_invalid(a), cmap=cm, vmin=vmin, vmax=vmax, extent=grid.extent,
                   origin="upper", interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.046).set_label(label)
    if boundary is not None:
        draw_boundary(ax, boundary)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    return im


def _prefix(synthetic: bool) -> str:
    return "SYNTHETIC TEST: " if synthetic else ""


# --------------------------------------------------------------------------- recipes

def plot_curves(family, layers: Mapping[str, np.ndarray] | None = None, out_path: Path | None = None,
                weights: str = "recipe"):
    """Each curve's function, with its role, weight and hard limits (red dashes). With layers (in the curve's
    unit), the distribution of the AOI's values is drawn under the curve, so the share beyond the nodes shows."""
    import matplotlib.pyplot as plt

    from .recipes import RecipeError

    recs = family.recipes
    try:
        w = family.modulating_weights(weights)
    except RecipeError:                         # a modulating curve without weight: show "w = ?"
        w = {}
    n = len(recs)
    cols = min(n, 4)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, r in zip(axes.ravel(), recs, strict=False):
        role = family.roles[r.variable]
        color = "#A8402F" if role == "limiting" else "#156052"
        x = np.asarray(r.x)
        lo, hi = x[0], x[-1]
        if layers is not None and r.variable in layers:
            v = np.asarray(layers[r.variable], dtype=float)
            v = v[np.isfinite(v)]
            if v.size:
                lo, hi = min(lo, np.percentile(v, 0.5)), max(hi, np.percentile(v, 99.5))
                ax2 = ax.twinx()
                ax2.hist(v, bins=40, range=(lo, hi), color="#9FB1BD", alpha=0.45)
                ax2.set_yticks([])
                out = np.mean((v < x[0]) | (v > x[-1]))
                ax.text(0.02, 0.04, f"{out:.0%} of cells beyond the nodes", transform=ax.transAxes,
                        fontsize=8, color="#555555")
        if r.low and r.high:
            ax.fill_between(x, r.low, r.high, color=color, alpha=0.15, lw=0)
        ax.plot(x, r.score, "-o", color=color, lw=2, ms=4, zorder=3)
        ax.axvspan(lo, x[0], color=GREY, alpha=0.5, lw=0)
        ax.axvspan(x[-1], hi, color=GREY, alpha=0.5, lw=0)
        for b in getattr(r, "limits", (None, None)):
            if b is not None:
                ax.axvline(b, color="#B23A48", ls="--", lw=1.2, zorder=4)
                lo, hi = min(lo, b), max(hi, b)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 1.02)
        ax.set_zorder(ax.get_zorder() + 1)
        ax.patch.set_visible(False)
        tag = (role if role != "modulating" else
               f"modulating, w = {w[r.variable]:.2f}" if r.variable in w else "modulating, w = ?")
        ax.set_title(f"{r.variable}\n({tag})", fontsize=10, color=color)
        ax.set_xlabel(r.unit, fontsize=8)
        ax.set_ylabel("score z", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Curves: {family.nbs}/{family.family}  (grey = beyond the nodes, red dashes = hard limit)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------- scores and index

def plot_scores(result, grid: Grid, synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """The 0-1 score z of each variable, one map each."""
    import matplotlib.pyplot as plt

    names = list(result.z)
    cols = min(len(names), 4)
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax, v in zip(axes.ravel(), names, strict=False):
        role = "limiting" if v in result.limiting else "modulating"
        _map(ax, result.z[v], grid, f"z: {v} ({role})", vmin=0, vmax=1, boundary=boundary)
    fig.suptitle(_prefix(synthetic) + "Score of each variable (grey: no data or outside the evidence)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_index(result, grid: Grid, synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """L, G, M, S, the pixel states and which limiting variable sets L."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    _map(axes[0, 0], result.L, grid, "L: minimum of the limiting scores", vmin=0, vmax=1, boundary=boundary)
    _map(axes[0, 1], result.G, grid, "G: eligible land cover (1) or not (0)", cmap="Greys", vmin=0, vmax=1,
         boundary=boundary)
    _map(axes[0, 2], result.M, grid, "M: weighted sum of the modulating scores", vmin=0, vmax=1,
         boundary=boundary)
    _map(axes[1, 0], result.S, grid, "S = L x G x M", vmin=0, vmax=1, label="suitability", boundary=boundary)

    codes = sorted(STATUS)
    cm = mcolors.ListedColormap([STATUS_COLORS[c] for c in codes])
    ax = axes[1, 1]
    ax.imshow(result.status, cmap=cm, vmin=-0.5, vmax=len(codes) - 0.5, extent=grid.extent, origin="upper",
              interpolation="nearest")
    shown = [c for c in codes if c != 5 or (result.status == 5).any()]   # "outside the study area" only if used
    ax.legend(handles=[mpatches.Patch(facecolor=STATUS_COLORS[c], edgecolor="#999999", label=STATUS[c])
                       for c in shown],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=7, frameon=False)
    ax.set_title("Pixel state", fontsize=10)
    ax.tick_params(labelsize=7)

    ax = axes[1, 2]
    if result.limiting:
        d = np.where(result.scored, result.driver, np.nan).astype(float)
        colors = _category_colors(len(result.limiting), "tab10")
        ax.imshow(np.ma.masked_invalid(d), cmap=mcolors.ListedColormap(colors), vmin=-0.5,
                  vmax=len(result.limiting) - 0.5, extent=grid.extent, origin="upper", interpolation="nearest")
        ax.legend(handles=[mpatches.Patch(color=colors[i], label=v) for i, v in enumerate(result.limiting)],
                  loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=7, frameon=False)
    else:
        ax.text(0.5, 0.5, "no limiting variable", ha="center", transform=ax.transAxes)
    ax.set_title("Which limiting variable sets L", fontsize=10)
    ax.tick_params(labelsize=7)
    fig.suptitle(_prefix(synthetic) + "Suitability index, approach 3", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_classes(classes, grid: Grid, synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """Score 0 as its own class, then the quantile classes, with the absolute range of the scores."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    k = classes.k
    names = ["score 0"] + ([sp.class_name(i, k) for i in range(1, k + 1)] if k > 1 else ["score > 0"])
    colors = ["#C3CCD2"] + [plt.get_cmap("YlGn")(0.25 + 0.75 * i / max(k - 1, 1)) for i in range(k)]
    c = np.where(classes.classes < 0, np.nan, classes.classes).astype(float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.imshow(np.ma.masked_invalid(c), cmap=mcolors.ListedColormap(colors).with_extremes(bad=GREY),
               vmin=-0.5, vmax=k + 0.5, extent=grid.extent, origin="upper", interpolation="nearest")
    if boundary is not None:
        draw_boundary(ax1, boundary)
    ax1.legend(handles=[mpatches.Patch(color=col, label=n) for col, n in zip(colors, names, strict=True)],
               loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    ax1.set_title("Suitability classes (grey: not scored)", fontsize=10)
    counts = [int((classes.classes == i).sum()) for i in range(k + 1)]
    ax2.bar(names, counts, color=colors)
    ax2.set_ylabel("cells")
    ax2.tick_params(axis="x", labelsize=8, rotation=30)
    s = classes.summary
    ax2.set_title(f"absolute S over positive scores: min {s['min']:.2f}, median {s['median']:.2f}, "
                  f"max {s['max']:.2f}", fontsize=9)
    fig.suptitle(_prefix(synthetic) + "Classes" + (f" ({classes.note})" if classes.note else ""),
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------- sensitivity

def plot_sensitivity(base, dres, loo: Mapping[str, Mapping], grid: Grid, synthetic: bool = False,
                     out_path: Path | None = None, boundary=None):
    """Dirichlet: median, 5-95% range and probability of the top quintile; leave one out: rank agreement."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    _map(axes[0], dres.median, grid, "Median S over the weight draws", vmin=0, vmax=1, boundary=boundary)
    _map(axes[1], dres.p95 - dres.p05, grid, "Width of the 5-95% range", cmap="magma_r", vmin=0,
         boundary=boundary)
    _map(axes[2], dres.p_top, grid, "Probability of the top quintile", cmap="RdYlGn", vmin=0, vmax=1,
         boundary=boundary)
    ax = axes[3]
    names = list(loo)
    rho = [loo[v]["spearman"] for v in names]
    kept = [loo[v]["top_retained"] for v in names]
    y = np.arange(len(names))
    ax.barh(y - 0.2, rho, height=0.4, color="#37388C", label="rank agreement (Spearman)")
    ax.barh(y + 0.2, kept, height=0.4, color="#1F8A70", label="top quintile retained")
    ax.set_yticks(y, [f"without {v}" for v in names], fontsize=8)
    ax.set_xlim(min(0.0, np.nanmin(rho + kept)), 1.0)
    ax.axvline(1.0, color="#999999", lw=0.8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.set_title("Leave one variable out", fontsize=10)
    fig.suptitle(_prefix(synthetic) + f"Sensitivity ({len(dres.spearman)} weight draws, concentration "
                 f"{dres.concentration:g})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------- variable audit

def _category_colors(n: int, cmap: str):
    import matplotlib.pyplot as plt

    base = plt.get_cmap(cmap)
    if base.N <= 20:                                   # a qualitative map: one colour per class
        return [base(i % base.N) for i in range(n)]
    return [base(i / max(n - 1, 1)) for i in range(n)]  # a continuous map: spread the classes along it


def draw_boundary(ax, units) -> None:
    """Outline every admin unit of a GeoDataFrame on a map axis, keeping the axis limits."""
    ax.autoscale(False)
    units.boundary.plot(ax=ax, color="#222222", lw=0.8, add_labels=False)


def plot_variable_audit(audit, grid: Grid, out_path: Path | None = None, boundary=None):
    """A map of one variable and its distribution (a histogram, or the share of each class)."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    s = audit.spec
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    prefix = "SYNTHETIC TEST: " if audit.synthetic else ""
    fig.suptitle(f"{prefix}{s.label} ({s.unit})", fontsize=13, fontweight="bold", x=0.02, ha="left")
    sub = f"{s.group} > {s.subgroup}  ·  {s.dataset}  ·  {audit.origin or 'not loaded'}"
    if audit.values is None:
        ax1.axis("off")
        ax2.axis("off")
        ax1.text(0.0, 0.6, "Not loaded.\n\n" + audit.error, fontsize=11, wrap=True, va="center")
        fig.text(0.02, 0.905, sub, fontsize=9, color="#555555")
        return fig
    v = audit.values
    extent = grid.extent
    if s.kind == "categorical" and s.class_labels:
        codes = sorted(s.class_labels)
        colors = _category_colors(len(codes), s.cmap)
        idx = np.full(v.shape, np.nan)
        for i, c in enumerate(codes):
            idx[v == c] = i
        ax1.imshow(np.ma.masked_invalid(idx), cmap=mcolors.ListedColormap(colors), vmin=-0.5, vmax=len(codes) - 0.5,
                   extent=extent, origin="upper", interpolation="nearest")
        present = [c for c in codes if c in audit.class_shares]
        ax1.legend(handles=[mpatches.Patch(color=colors[codes.index(c)], label=s.class_labels[c]) for c in present],
                   loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
        shares = sorted(audit.class_shares.items(), key=lambda kv: kv[1])
        ax2.barh([s.class_labels.get(c, str(c)) for c, _ in shares], [100 * f for _, f in shares],
                 color=[colors[codes.index(c)] if c in codes else "#999999" for c, _ in shares])
        ax2.set_xlabel("share of cells with data (%)")
    else:
        cm = plt.get_cmap(s.cmap).with_extremes(bad="#d9d9d9")
        im = ax1.imshow(np.ma.masked_invalid(v), cmap=cm, extent=extent, origin="upper")
        plt.colorbar(im, ax=ax1, fraction=0.046).set_label(s.unit)
        known = v[np.isfinite(v)]
        ax2.hist(known, bins=30, color="#0F6E56", edgecolor="white")
        ax2.set_xlabel(s.unit)
        ax2.set_ylabel("cells")
        if s.plausible is not None:
            for edge in s.plausible:
                if known.min() <= edge <= known.max():
                    ax2.axvline(edge, color="#D9822B", ls="--", lw=1)
    if boundary is not None:
        draw_boundary(ax1, boundary)
    ax1.set_xlabel("longitude")
    ax1.set_ylabel("latitude")
    fig.text(0.02, 0.905, sub, fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    if out_path is not None:
        fig.savefig(out_path, dpi=140)
    return fig


def plot_group_overview(audits, grid: Grid, title: str, out_path: Path | None = None, boundary=None):
    """Small maps of every variable of a group side by side."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    audits = list(audits)
    fig, axes = _panels(len(audits))
    for ax, a in zip(axes, audits, strict=False):
        s = a.spec
        ax.set_title(f"{s.label}\n({s.unit})", fontsize=10)
        if a.values is None:
            ax.text(0.5, 0.5, "not loaded", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        if s.kind == "categorical" and s.class_labels:
            codes = sorted(s.class_labels)
            idx = np.full(a.values.shape, np.nan)
            for i, c in enumerate(codes):
                idx[a.values == c] = i
            cm = mcolors.ListedColormap(_category_colors(len(codes), s.cmap))
            ax.imshow(np.ma.masked_invalid(idx), cmap=cm, vmin=-0.5, vmax=len(codes) - 0.5, extent=grid.extent,
                      origin="upper", interpolation="nearest")
        else:
            cm = plt.get_cmap(s.cmap).with_extremes(bad="#d9d9d9")
            im = ax.imshow(np.ma.masked_invalid(a.values), cmap=cm, extent=grid.extent, origin="upper")
            plt.colorbar(im, ax=ax, fraction=0.046)
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.tick_params(labelsize=8)
    prefix = "SYNTHETIC TEST: " if any(a.synthetic for a in audits) else ""
    fig.suptitle(prefix + title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if out_path is not None:
        fig.savefig(out_path, dpi=140)
    return fig


def plot_weights(options: Mapping[str, Mapping[str, float]], out_path: Path | None = None):
    """Modulating weights side by side, one group of bars per variable and one bar per option."""
    import matplotlib.pyplot as plt

    names = sorted({v for w in options.values() for v in w})
    labels = list(options)
    colors = _category_colors(len(labels), "Set2")
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 3.6))
    width = 0.8 / max(len(labels), 1)
    for i, lab in enumerate(labels):
        vals = [options[lab].get(v, 0.0) for v in names]
        xs = np.arange(len(names)) + (i - (len(labels) - 1) / 2) * width
        bars = ax.bar(xs, vals, width, label=lab, color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(names)), names, fontsize=9)
    ax.set_ylabel("weight in M", fontsize=9)
    ax.set_ylim(0, max(0.6, max(max(w.values(), default=0) for w in options.values()) + 0.1))
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Modulating weights (each option sums to 1)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_path)


def plot_correlation(correlation: Mapping[str, Mapping[str, float]], out_path: Path | None = None,
                     title: str = "Correlation between the modulating scores"):
    """Heatmap of a correlation table (as CRITIC reports it)."""
    import matplotlib.pyplot as plt

    names = list(correlation)
    R = np.array([[correlation[a].get(b, np.nan) for b in names] for a in names])
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 2, 1.0 * len(names) + 1.2))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(R[i, j]) > 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title(title, fontsize=10)
    return _save(fig, out_path)


def _panels(n: int):
    """A figure with up to three small maps a row, and its axes in order. Unused axes are hidden."""
    import matplotlib.pyplot as plt

    cols = min(3, max(n, 1))
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    return fig, axes.ravel()


def plot_flags(flags, grid: Grid, title: str, out_path: Path | None = None, boundary=None, inside=None):
    """One yes/no map per entry of `flags` ({title: map}), with the share of known cells flagged.

    `inside` (True in the study area) leaves the cells outside it blank instead of drawing them as unknown.
    """
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches

    fig, axes = _panels(len(flags))
    colors = {"not flagged": "#eeeeee", "flagged": "#c0392b", "unknown (no data)": "#8a8a8a"}
    cmap = mcolors.ListedColormap(list(colors.values())).with_extremes(bad="#ffffff")
    for ax, (name, flagged) in zip(axes, flags.items(), strict=False):
        shown = np.where(np.isnan(flagged), 2.0, flagged)           # 0 not flagged, 1 flagged, 2 unknown
        if inside is not None:
            shown = np.where(inside, shown, np.nan)
        ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=-0.5, vmax=2.5, extent=grid.extent, origin="upper",
                  interpolation="nearest")
        ax.set_title(f"{name}\n{np.nanmean(flagged):.1%} of known cells flagged", fontsize=10)
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="#999999", label=n) for n, c in colors.items()],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    if out_path is not None:
        fig.savefig(out_path, dpi=140)
    return fig


def _space_states(ax, space, grid: Grid) -> None:
    """The state of every cell on one map, with its legend below."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches

    codes = sorted(sp.STATE)
    ax.imshow(space.state, cmap=mcolors.ListedColormap([SPACE_COLORS[c] for c in codes]), vmin=-0.5,
              vmax=len(codes) - 0.5, extent=grid.extent, origin="upper", interpolation="nearest")
    shown = [c for c in codes if (space.state == c).any() and c != sp.OUTSIDE_AOI]
    ax.legend(handles=[mpatches.Patch(facecolor=SPACE_COLORS[c], edgecolor="#999999", label=sp.STATE[c])
                       for c in shown],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False, ncol=2)
    kept = ", ".join(sp.class_name(c, space.k) for c in sorted(space.keep, reverse=True)) or "none"
    ax.set_title(f"Opportunity space (suitability classes kept: {kept})", fontsize=10)


def _hatch(ax, cells: np.ndarray, grid: Grid) -> None:
    """Grey hatching over some cells: the mark for "not assessed" and "unknown"."""
    import matplotlib.pyplot as plt

    if cells.any() and min(cells.shape) > 1:
        lon, lat = grid.cell_centres()
        with plt.rc_context({"hatch.color": "#6E6E6E", "hatch.linewidth": 0.6}):
            ax.contourf(lon, lat, cells.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])


def plot_space(space, grid: Grid, synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """The state of every cell, and the number of warnings on the cells in the opportunity space."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    _space_states(ax1, space, grid)

    n_warn = sum(r["action"] == "warn" for r in space.rules.values())
    colors = {"not in the space": SPACE_COLORS[sp.OUT_SUITABILITY],
              **dict(zip(["no warning", "1 warning", "2 warnings", "3 or more"], WARNING_COLORS, strict=True))}
    count = np.where(space.inside, np.minimum(space.warnings, 3), -1).astype(float)
    count[space.state == sp.OUTSIDE_AOI] = np.nan
    ax2.imshow(np.ma.masked_invalid(count), extent=grid.extent, origin="upper", interpolation="nearest",
               cmap=mcolors.ListedColormap(list(colors.values())).with_extremes(bad="#FFFFFF"), vmin=-1.5, vmax=3.5)
    ax2.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="#999999", label=n) for n, c in colors.items()],
               loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False, ncol=5)
    ax2.set_title(f"Warnings on the cells in the space ({n_warn} rule{'s' if n_warn != 1 else ''} set to warn)",
                  fontsize=10)
    for ax in (ax1, ax2):
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.tick_params(labelsize=7)
    fig.suptitle(_prefix(synthetic) + "Opportunity space: suitability classes kept, minus project-risk exclusions",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_opportunity(classified, space, grid: Grid, synthetic: bool = False, out_path: Path | None = None,
                     boundary=None):
    """One map per assessed variable: the class of each cell of the opportunity space."""
    import textwrap

    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches

    from .opportunity import LABELS, NOT_ASSESSED

    shown = {v: c for v, c in classified.items() if c.assessed}
    fig, axes = _panels(len(shown))
    colors = [NOT_IN_SPACE_COLOR, NOT_ASSESSED_COLOR, *CONCERN_COLORS]      # codes -2, -1, 0, 1, 2, 3
    cmap = mcolors.ListedColormap(colors).with_extremes(bad="#FFFFFF")
    for ax, c in zip(axes, shown.values(), strict=False):
        codes = np.where(space.inside, c.classes, -2).astype(float)
        codes[space.state == sp.OUTSIDE_AOI] = np.nan
        ax.imshow(np.ma.masked_invalid(codes), cmap=cmap, vmin=-2.5, vmax=3.5, extent=grid.extent, origin="upper",
                  interpolation="nearest")
        _hatch(ax, space.inside & (c.classes == NOT_ASSESSED), grid)
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.set_title(c.rule.label, fontsize=10, fontweight="bold")
        ax.set_xlabel(textwrap.fill(c.rule.measure, 64), fontsize=8)
        ax.tick_params(labelsize=7)
    handles = [mpatches.Patch(facecolor=color, edgecolor="#999999", label=LABELS[code])
               for code, color in zip(range(4), CONCERN_COLORS, strict=True)]
    handles.append(mpatches.Patch(facecolor=NOT_ASSESSED_COLOR, edgecolor="#6E6E6E", hatch="////", label="not assessed"))
    handles.append(mpatches.Patch(facecolor=NOT_IN_SPACE_COLOR, edgecolor="#999999", label="not in the space"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.suptitle(_prefix(synthetic) + "What is in the opportunity space: the class of each variable",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=3.0)          # room for the measure under each map
    return _save(fig, out_path)


def plot_priority(space, priority, threshold: float, grid: Grid, labels: Mapping[str, str] | None = None,
                  synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """Three maps: the opportunity space, the priority of its cells, and the cells that are hotspots.

    `labels` gives the name to show for each weighted variable.
    """
    import textwrap

    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.9))
    _space_states(ax1, space, grid)
    outside = space.state == sp.OUTSIDE_AOI
    ramp = mcolors.LinearSegmentedColormap.from_list("concern", CONCERN_COLORS).with_extremes(bad="#FFFFFF")

    under = np.where(priority.unknown, 1.0, 0.0)                   # what lies under the priority: no space, or unknown
    under[outside] = np.nan
    ax2.imshow(np.ma.masked_invalid(under), cmap=mcolors.ListedColormap([NOT_IN_SPACE_COLOR, NOT_ASSESSED_COLOR]),
               vmin=-0.5, vmax=1.5, extent=grid.extent, origin="upper", interpolation="nearest")
    shown = ax2.imshow(np.ma.masked_invalid(priority.H), cmap=ramp.with_extremes(bad=(0, 0, 0, 0)), vmin=0, vmax=1,
                       extent=grid.extent, origin="upper", interpolation="nearest")
    fig.colorbar(shown, ax=ax2, fraction=0.035, pad=0.02).set_label("priority: 0 all none, 1 all high", fontsize=8)
    weights = ", ".join(f"{(labels or {}).get(v, v)} {w:.0%}" for v, w in priority.weights.items())
    ax2.set_title("Priority of the cells in the space", fontsize=10)
    ax2.set_xlabel(textwrap.fill(f"weights: {weights}", 70), fontsize=8)

    with np.errstate(invalid="ignore"):
        hot = priority.H >= threshold - 1e-12
    codes = np.where(hot, 2.0, np.where(priority.unknown, 1.0, np.where(space.inside, 0.0, -1.0)))
    codes[outside] = np.nan
    colors = {"not in the space": NOT_IN_SPACE_COLOR, "in the space, under the threshold": CONCERN_COLORS[0],
              "priority unknown": NOT_ASSESSED_COLOR, "hotspot": CONCERN_COLORS[3]}
    ax3.imshow(np.ma.masked_invalid(codes), cmap=mcolors.ListedColormap(list(colors.values())).with_extremes(bad="#FFFFFF"),
               vmin=-1.5, vmax=2.5, extent=grid.extent, origin="upper", interpolation="nearest")
    handles = [mpatches.Patch(facecolor=c, edgecolor="#6E6E6E" if n == "priority unknown" else "#999999", label=n,
                              hatch="////" if n == "priority unknown" else None) for n, c in colors.items()]
    ax3.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False, ncol=2)
    ax3.set_title(f"Hotspots: priority of {threshold:g} or more", fontsize=10)
    for ax in (ax1, ax2, ax3):
        if ax is not ax1:
            _hatch(ax, priority.unknown, grid)
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.tick_params(labelsize=7)
    fig.suptitle(_prefix(synthetic) + "Where to start: the opportunity space, its priority and the hotspots",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_climate_risk(classes, space, grid: Grid, synthetic: bool = False, out_path: Path | None = None,
                      boundary=None):
    """Hazard x exposure (exposure.CLASSES): over the study area, and only on the cells in the opportunity space."""
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    from . import exposure

    colors = {exposure.NO_RISK: "#E8E8E8", exposure.RISK: "#EDA621", exposure.REDUCIBLE: "#17639A"}
    cmap = mcolors.ListedColormap(list(colors.values())).with_extremes(bad="#FFFFFF")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    in_space = np.where(space.inside, classes, np.nan)
    for ax, values, title in zip(axes, (classes, in_space), ("Study area", "Opportunity space"), strict=True):
        ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-0.5, vmax=2.5, extent=grid.extent, origin="upper",
                  interpolation="nearest")
        if boundary is not None:
            draw_boundary(ax, boundary)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)
    fig.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="#999999", label=exposure.CLASSES[k])
                        for k, c in colors.items()], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(_prefix(synthetic) + "Climate risk: hazards on people, buildings, roads or cropland", fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out_path)


def plot_exposed(most, grid: Grid, synthetic: bool = False, out_path: Path | None = None, boundary=None):
    """One map per kind of exposure (exposure.assess): the most any one hazard reaches in each cell."""
    from . import exposure

    shown = {"population": ("People", "YlOrBr"), "built_up": ("Built-up land", "Greys"), "roads": ("Roads", "Purples"),
             "cropland": ("Cropland", "YlGn")}
    fig, axes = _panels(len(most))
    for ax, (name, values) in zip(axes, most.items(), strict=False):
        title, cmap = shown[name]
        # the 98th percentile as the top of the scale, so a few dense towns do not leave the rest blank
        top = float(np.nanpercentile(values, 98)) or None
        _map(ax, values, grid, f"{title} exposed", cmap, 0, top,
             f"{exposure.UNITS[name]} per cell", boundary)
    fig.suptitle(_prefix(synthetic) + "Exposed to the hazards: the most any one hazard reaches", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_path)
