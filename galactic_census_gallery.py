"""Reproducible, source-labelled figures from completed Galactic Census experiments.

Figures are derived only from experiment arrays returned by the model. The
package does not manufacture Galaxy maps or interpolate unsupported outcomes.
Finite Monte Carlo spreads are explicitly NOT Bayesian scientific intervals.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable

import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, PercentFormatter
import numpy as np

NAVY = "#19324f"
BLUE = "#2867a0"
TEAL = "#178b85"
AMBER = "#d88b31"
GREY = "#687687"
PURPLE = "#8269ac"
RED = "#b44b53"
SERIES = [BLUE, TEAL, AMBER, PURPLE, RED]
PLOT_DPI = 185


def _data(exp: dict, key: str) -> np.ndarray:
    return np.asarray(exp.get(key, []), dtype=float).reshape(-1)


def _finite(exp: dict, key: str) -> np.ndarray:
    arr = _data(exp, key)
    return arr[np.isfinite(arr)]


def _q(data: np.ndarray) -> tuple[float, float, float] | None:
    good = np.asarray(data, dtype=float)
    good = good[np.isfinite(good)]
    if not len(good):
        return None
    if len(good) == 1:
        return (float(good[0]),) * 3
    return tuple(map(float, np.percentile(good, [5, 50, 95])))


def _label(exp: dict, i: int) -> str:
    label = str(exp.get("label", f"Scenario {i + 1}"))
    label = re.sub(r"\s+", " ", label)
    label = label.replace("/full_extinction_model", "").replace("/weighted_galaxy", " / weighted")
    label = label.replace("/configured", "").replace("/fast_no_extinction_effect", " / fast")
    return label[:46] + ("..." if len(label) > 46 else "")


def _note(ax, s: str = "Unavailable or unresolved for this run") -> None:
    ax.text(.5, .5, s, transform=ax.transAxes, ha="center", va="center", color=GREY, fontsize=11,
            bbox={"facecolor": "#f1f5f8", "edgecolor": "none", "boxstyle": "round,pad=0.7"})
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _base(title: str, subtitle: str, nrows: int = 1, ncols: int = 1,
          figsize: tuple[float, float] = (12.8, 6.5)):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, constrained_layout=False)
    fig.set_facecolor("white")
    fig.subplots_adjust(left=.27 if nrows > 1 else .115, right=.955,
                        top=.82, bottom=.145 if nrows > 1 else .22, hspace=.51)
    fig.suptitle(title, x=.065, y=.965, ha="left", fontsize=18, fontweight="bold", color=NAVY)
    fig.text(.065, .920, subtitle, ha="left", va="top", fontsize=10.4, color=GREY)
    fig.text(.065, .035,
             "Galactic Census | Conditional scenario output, not measured Galaxy abundance. "
             "Whiskers are 5–95% between-MCR spread, not scientific confidence intervals.",
             ha="left", va="bottom", fontsize=8.6, color=GREY)
    for ax in axes.flat:
        ax.grid(axis="x", color="#e0e6ea", linestyle="-", linewidth=.8, alpha=.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9.4)
    return fig, axes


def _whiskers(ax, experiments: list[dict], key: str, color: str, *, is_probability=False):
    labels, points, ranges = [], [], []
    for i, exp in enumerate(experiments):
        q = _q(_data(exp, key))
        if q is None:
            continue
        labels.append(_label(exp, i))
        ranges.append(q)
        points.append(q[1])
    if not ranges:
        _note(ax)
        return
    ys = np.arange(len(ranges))
    left = np.array([max(0., med - low) for low, med, hi in ranges])
    right = np.array([max(0., hi - med) for low, med, hi in ranges])
    ax.errorbar(points, ys, xerr=[left, right], fmt="o", color=color,
                ecolor=color, capsize=4, markersize=7, lw=2)
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    if is_probability:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0., 1.03)
    else:
        from matplotlib.ticker import StrMethodFormatter
        largest = max(hi for low, med, hi in ranges)
        ax.set_xlim(0, max(1.0, largest * 1.18))
        if largest <= 1:
            ax.set_xticks([0, 1])
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        else:
            ax.xaxis.set_major_formatter(EngFormatter())
    ax.margins(y=.22)
    for y, point in zip(ys, points):
        ax.annotate(f"{point:,.3g}", (point, y), xytext=(5, -12), textcoords="offset points", fontsize=8.6, color=color)


def _has_warning(experiments, flag, estimator=None):
    return any(flag in d.get("warnings", ()) and (estimator is None or d.get("estimator") == estimator)
               for exp in experiments for d in exp.get("run_diagnostics", ()))


def _population(experiments: list[dict]):
    metrics = [
        ("n_intel", "CETI births by present epoch", BLUE),
        ("n_ever", "CETI births through simulation horizon", PURPLE),
        # n_alive integrates the *species* lifetime (t_civ_mean, 350 kyr by
        # default: the age of Homo sapiens so far, a lower bound on species
        # duration). It is not a count of technological civilizations.
        ("n_alive", "Expected intelligent species alive now (species-lifetime count)", TEAL),
    ]
    if any(len(_finite(exp, "n_technological_scenario")) for exp in experiments):
        metrics.append(("n_technological_scenario",
                        "Expected technological civilizations now (conditional tech-phase scenario)", AMBER))
    subtitle = "Milky Way-equivalent scenario counts | each dot is the median across completed MCRs"
    if _has_warning(experiments, "trend_alive_short_timescale_unresolved_flag", "trend_adjusted_birth_history"):
        subtitle = "Present-day values are extrapolations. At least one run has too few recent births to check the fitted rate."
    fig, axes = _base("Population outcomes", subtitle,
                      len(metrics), 1, (12.8, 3.35 * len(metrics)))
    for ax, (key, title, color) in zip(axes.flat, metrics):
        _whiskers(ax, experiments, key, color)
        ax.set_title(title, loc="left", fontsize=11.5, color=NAVY, pad=10)
        if key == "n_alive":
            unresolved = sum(1 for exp in experiments if not len(_finite(exp, "n_alive")))
            if unresolved:
                ax.text(.99, .03, f"{unresolved} scenario(s) unresolved", transform=ax.transAxes,
                        ha="right", va="bottom", color=RED, fontsize=9)
    return fig


def _estimators(experiments: list[dict]):
    fig, axes = _base("Alive-now estimator diagnostics",
                      "Independent MCR realizations | zero direct survivors are not evidence of zero expected survivors",
                      2, 1, (12.8, 9.0))
    ax, ax2 = axes.flat
    series = [
        ("n_alive", "Selected estimator", TEAL),
        ("n_alive_trend", "Trend-adjusted", BLUE),
        ("n_alive_adaptive", "Adaptive window", PURPLE),
        ("n_alive_convolution", "Legacy convolution", AMBER),
    ]
    exp = experiments[0]
    if not len(_finite(exp, "n_alive")):
        ax.text(.99, .03, "Selected alive-now estimate unresolved; legacy diagnostics may be zero",
                transform=ax.transAxes, ha="right", va="bottom", color=RED, fontsize=9)
    seen = 0
    for key, label, color in series:
        values = _data(exp, key)
        if not len(values):
            continue
        good = np.isfinite(values)
        if not np.any(good):
            continue
        x = np.arange(1, len(values) + 1)
        ax.plot(x[good], values[good], "o-", label=label, color=color, ms=4, lw=1.4, alpha=.95)
        seen += 1
    if seen:
        ax.set_xlabel("Realization number (first scenario)")
        ax.set_ylabel("Expected alive-now count")
        ax.legend(ncol=2, fontsize=8.9, frameon=False, loc="upper right")
    else:
        _note(ax)
    ax.set_title("Estimator comparison (one scenario; no pooled assumptions)", loc="left", fontsize=11.5, color=NAVY)
    ess = _data(exp, "trend_effective_cells")
    recent = _data(exp, "trend_recent_support")
    if len(ess) and np.any(np.isfinite(ess)):
        x = np.arange(1, len(ess) + 1)
        width = .35
        ax2.bar(x-width/2, np.nan_to_num(ess, nan=0.), width, label="Effective eligible birth samples", color=BLUE)
        if len(recent) == len(ess):
            ax2.bar(x+width/2, np.nan_to_num(recent, nan=0.), width, label="Support within last 100 Myr", color=AMBER)
        ax2.legend(fontsize=9, frameon=False)
        ax2.set_xlabel("Realization number (first scenario)")
        ax2.set_ylabel("Sample support")
    else:
        _note(ax2, "No estimator support diagnostics available")
    ax2.set_title("Sampling support — fewer recent samples mean higher extrapolation risk",
                  loc="left", fontsize=11.5, color=NAVY)
    return fig


def _birth_history(experiments: list[dict]):
    candidates = [e for e in experiments if len(e.get("birth_hist_runs", []))]
    if not candidates:
        return None
    fig, axes = _base("Civilization birth history", "Sampled historic CETI births, averaged per MCR | not a smoothed estimate of today's birth rate",
                      1, 1, (12.8, 6.7))
    ax = axes[0, 0]
    count = 0
    for i, exp in enumerate(candidates[:5]):
        hist_runs = exp.get("birth_hist_runs", [])
        if not hist_runs:
            continue
        hist = np.asarray(hist_runs, dtype=float)
        if hist.ndim != 2 or hist.shape[1] == 0 or not np.any(hist > 0):
            continue
        width = float(exp.get("birth_hist_bin_gyr", np.nan))
        if not np.isfinite(width) or width <= 0:
            continue
        age_gyr = (np.arange(hist.shape[1])+.5)*width
        vals = np.mean(hist, axis=0)/width
        ax.step(age_gyr, vals, where="mid", label=_label(exp, i), lw=1.5, color=SERIES[i % len(SERIES)])
        count += 1
    if not count:
        plt.close(fig)
        return None
    ax.set_xlabel("Lookback from present (Gyr)")
    ax.set_ylabel("Weighted births per Gyr per MCR")
    ax.legend(fontsize=9, frameon=False)
    ax.set_xlim(left=0)
    return fig


def _habitation(experiments: list[dict]):
    statuses = ["-1", "0", "0.5", "1", "2", "4"]
    # Default five-stage reading: 1 stage = early microbial, 2-3 = Proterozoic-
    # grade (eukaryotes, multicellularity), 4 = animal/complex, 5 = CETI.
    names = ["Sterilized", "No completed step", "Early microbial", "Proterozoic-grade\n(eukaryotes, multicellular)",
             "Animal / complex", "Final stage reached"]
    fig, axes = _base("Developmental stages in eligible episodes today",
                      "Median counts for valid snapshots. Reaching the final stage does not imply survival or active technology today.",
                      1, 1, (12.8, 6.6))
    ax = axes[0, 0]
    x = np.arange(len(statuses))
    offset = .8 / max(1, min(len(experiments), 6))
    count = 0
    for i, exp in enumerate(experiments[:6]):
        hab = exp.get("hab_present") or exp.get("hab") or {}
        values = []
        for k in statuses:
            val = _q(np.asarray(hab.get(k, []), dtype=float))
            values.append(val[1] if val else 0.)
        if not any(values):
            continue
        ax.bar(x - .4 + offset*(i+.5), values, width=offset*.92,
               label=_label(exp, i), color=SERIES[i % len(SERIES)], alpha=.9)
        count += 1
    if not count:
        _note(ax)
    else:
        ax.set_xticks(x, names, rotation=18, ha="right")
        ax.set_ylabel("Median equivalent count (log scale)")
        ax.set_yscale("symlog", linthresh=1)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
    return fig


def _galactic_radius(experiments: list[dict]):
    available = [(i, exp, _finite(exp, "r_intel")) for i, exp in enumerate(experiments)]
    available = [(i, e, r) for i, e, r in available if len(r)]
    if not available:
        return None
    fig, axes = _base("Galactic distribution of CETI hosts",
                      "Reservoir-sampled Galactocentric radii of modeled civilization hosts, not positions of currently surviving civilizations",
                      1, 1, (12.8, 6.8))
    ax = axes[0, 0]
    rmax = max(20., float(np.percentile(np.concatenate([r for _, _, r in available]), 99.5)))
    bins = np.linspace(0, min(30., rmax), 55)
    for i, exp, data in available[:5]:
        ax.hist(data, bins=bins, histtype="step", density=True, linewidth=1.8,
                label=f"{_label(exp, i)} (n={len(data):,})", color=SERIES[i % len(SERIES)])
    ax.axvline(8.2, color=AMBER, ls="--", linewidth=1.6, label="Solar radius (~8.2 kpc)")
    ax.set_xlabel("Galactocentric radius (kpc)")
    ax.set_ylabel("Sampled host density per kpc")
    ax.legend(fontsize=8.4, frameon=False)
    return fig


def _nearest(experiments: list[dict]):
    if not any(len(_finite(e, "nearest_alive_civ_ly")) or len(_finite(e, "probability_any_alive_civ")) for e in experiments):
        return None
    subtitle = "Distance assumes at least one survivor. The probability uses a Poisson count model."
    if _has_warning(experiments, "nearest_distance_sparse_tail_flag"):
        subtitle = "Local distances are unresolved in one or more runs. Values show conditional extrapolations under a Poisson model."
    fig, axes = _base("Nearest surviving intelligent species", subtitle,
                      2, 1, (12.8, 8.8))
    ax, ax2 = axes.flat
    _whiskers(ax, experiments, "nearest_alive_civ_ly", BLUE)
    ax.set_title("Conditional nearest distance from the Solar position", loc="left", color=NAVY, fontsize=11.5)
    ax.set_xlabel("Light-years")
    _whiskers(ax2, experiments, "probability_any_alive_civ", TEAL, is_probability=True)
    ax2.set_title("Probability at least one is extant", loc="left", color=NAVY, fontsize=11.5)
    ax2.set_xlabel("Probability")
    return fig


def _contact(experiments: list[dict]):
    items = []
    for i, exp in enumerate(experiments):
        distances = _finite(exp, "icp_dx")
        contact = _data(exp, "icp_ds2")
        if len(distances) and len(contact) == len(distances):
            items.append((i, exp, distances, contact))
    if not items:
        return None
    fig, axes = _base("Sampled inter-civilization pair geometry", "Simulation pair diagnostics only; not a detection probability or comprehensive Galaxy contact network",
                      1, 1, (12.8, 6.8))
    ax = axes[0, 0]
    for i, exp, dist, contact in items[:5]:
        # Separation dx is in kpc. Draw connection-conditioned distributions
        # without treating unrepresented pairs as unconnected.
        good = contact >= 0
        if np.any(good):
            ax.hist(dist[good]*3261.56, bins=40, density=True, histtype="step", lw=1.7,
                    label=_label(exp, i) + " (co-temporal)", color=SERIES[i % len(SERIES)])
    if not ax.has_data():
        plt.close(fig)
        return None
    ax.set_xlabel("Pair separation (light-years)")
    ax.set_ylabel("Density of co-temporal sampled pairs")
    ax.legend(fontsize=8.5, frameon=False)
    return fig


FIGURES: tuple[tuple[str, Callable[[list[dict]], Any], str], ...] = (
    ("01_population_outcomes", _population, "CETI totals, intelligent species alive now (species lifetime) and technological-phase scenario counts with MCR spread"),
    ("02_alive_now_diagnostics", _estimators, "Alternative alive-now estimators and sample-support diagnostics"),
    ("03_birth_history", _birth_history, "Weighted simulated civilization birth-history histogram"),
    ("04_habitation_states", _habitation, "Developmental stages in eligible episodes today"),
    ("05_galactic_radius", _galactic_radius, "Galactocentric radius distribution of modeled CETI hosts"),
    ("06_nearest_civilization", _nearest, "Nearest distance conditional on extant CETIs and Poisson probability"),
    ("07_pair_contact", _contact, "Co-temporal sampled civilization-pair separations"),
)


def render_gallery(experiments: list[dict], destination: str | Path, *, svg: bool = True) -> dict:
    """Produce source-labelled publication candidate figures and a manifest.

    Figures with no source observations are skipped. Errors in image output are
    not silently converted into successful simulation results.
    """
    if not experiments:
        raise ValueError("Cannot render a gallery without experiment outputs")
    directory = Path(destination).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "format": "Galactic Census scientific visualization gallery v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "physics_versions": sorted({str(e.get("physics_version", "unknown")) for e in experiments}),
        "interpretation": "Exploratory scenario output; repeated-run ranges are not posterior or empirical confidence intervals",
        "scenarios": [{"label": e.get("label"), "n_realizations": len(_data(e, "n_intel")),
                       "alive_now_finite": int(len(_finite(e, "n_alive"))),
                       "run_metadata": dict(e.get("run_metadata", {})),
                       "parameters": {key: e.get("params", {}).get(key) for key in (
                           "environment_model", "climate_model", "alive_now_estimator",
                           "abiogenesis_clock", "abiogenesis_restart_mode", "copt_water_model",
                           "f_life", "t_civ_mean", "technological_phase_duration_gyr"
                       ) if key in e.get("params", {})}} for e in experiments],
        "generated": [], "skipped": [],
    }
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "savefig.facecolor": "white",
                         "axes.labelcolor": NAVY, "text.color": NAVY}):
        for name, plot, description in FIGURES:
            fig = plot(experiments)
            if fig is None:
                manifest["skipped"].append({"figure": name, "reason": "no applicable simulation data"})
                continue
            try:
                files = []
                for extension in (["png", "svg"] if svg else ["png"]):
                    output = directory / f"{name}.{extension}"
                    fig.savefig(output, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=.35)
                    files.append(output.name)
                manifest["generated"].append({"figure": name, "description": description, "files": files})
            finally:
                plt.close(fig)
    target = directory / "gallery_manifest.json"
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nScientific figure gallery: {directory} ({len(manifest['generated'])} figures)", flush=True)
    for record in manifest["generated"]:
        print(f"  {record['figure']}.png", flush=True)
    return manifest
