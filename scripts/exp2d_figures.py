"""Figures for Experiment 2-D, drawn from Experiment.analyze()'s tables.

One main figure with four panels that carry the argument, in order:
  a  what the guarantee looks like in ONE run
  b  the same for EVERY run: the bound stays above the truth
  c  what a certified stop delivered, against what it promised
  d  how sure this many runs make us

and two supporting figures (safety margin, paper size). Every number and
every statement on a figure or in a caption is computed from the data, so
a violated bound would show up as such: nothing here assumes success.

Two colours throughout. BLUE = what the agent claims, ORANGE = the truth,
which only the withheld oracle knows.
"""
from __future__ import annotations

import math
from pathlib import Path

from exp2d import cp_upper, short_field
from webaggs.files import firmly

BLUE, ORANGE, RED = "#2a78d6", "#d9541e", "#b3261e"
INK, MUTED, GRID, PALE = "#111111", "#5c5b57", "#e6e5e1", "#f7e3e0"
PAGE = 7.0                                       # inches: full text width


def style() -> None:
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                            "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.titlelocation": "left", "axes.titlepad": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.7,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.grid": False, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, A, folder: Path, stem: str) -> None:
    """PDF for the paper, PNG for everything else."""
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        firmly(fig.savefig, folder / f"{stem}.{ext}", dpi=300,
               bbox_inches="tight", seconds=20.0)


def load(folder: Path) -> dict:
    """What Experiment.analyze() returned, read back from its saved tables:
    a figure can be redrawn without grading the runs again."""
    import csv
    import json

    def rows(name):
        with open(folder / name, encoding="utf-8", newline="") as f:
            return [{k: _value(k, v) for k, v in r.items()}
                    for r in csv.DictReader(f)]
    summary = json.loads((folder / "summary.json").read_text("utf-8"))
    P, stops = summary["protocol"], {}
    for s in rows("stops.csv"):
        stops.setdefault((s.pop("cohort"), s.pop("doi")), []).append(s)
    runs = [{**r, "stops": stops[r["cohort"], r["doi"]]}
            for r in rows("runs.csv")]
    return {"P": P, "summary": summary, "steps": rows("steps.csv"),
            "runs": [r for r in runs if r["cohort"] == P["cohort"]],
            "prior": [r for r in runs if r["cohort"] != P["cohort"]]}


def _value(key: str, v: str):
    if key in ("title", "doi", "field", "cohort", "live_stop") or v == "":
        return v
    x = float(v)
    return int(x) if x.is_integer() and "." not in v else x


def _stamp(fig, A) -> None:
    """Results that are not the final ones say so on the figure itself."""
    s = A["summary"]
    word = "SIMULATED DATA" if s["simulated"] else \
        "INTERIM, cohort not complete" if s["interim"] else ""
    if word:
        fig.text(0.995, 0.995, word, ha="right", va="top", fontsize=8,
                 color=RED, fontweight="bold")


def _pct(axis) -> None:
    from matplotlib.ticker import FuncFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{100 * v:.0f}%"))


def _steps_of(A) -> dict[int, list[dict]]:
    by: dict[int, list[dict]] = {}
    for s in A["steps"]:
        by.setdefault(s["run"], []).append(s)
    return by


def example_run(A) -> dict:
    """The run shown in panel a, by rule: the certified run whose final
    bound is the median one (all runs if none certified)."""
    runs = [r for r in A["runs"] if r["certified"]] or A["runs"]
    return sorted(runs, key=lambda r: (r["bound_end"], r["run"]))[
        len(runs) // 2]


# ---- panels ------------------------------------------------------------------
def panel_one_run(ax, A) -> None:
    P, r = A["P"], example_run(A)
    s = _steps_of(A)[r["run"]]
    x = [p["step"] for p in s]
    claimed, unseen = [p["claimed"] for p in s], [p["unseen"] for p in s]
    ax.fill_between(x, 0, unseen, color=ORANGE, alpha=0.30, lw=0)
    ax.plot(x, unseen, color=ORANGE, lw=1.4)
    ax.plot(x, claimed, color=BLUE, lw=1.8)
    ax.axhline(P["eps"], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(0, x[-1] * 1.02)
    ax.set_ylim(0, 1.06)
    # the label starts where the orange curve has passed below the line
    k = next((q for q, u in enumerate(unseen) if u < P["eps"] - 0.02), 0)
    ax.text(x[k] + x[-1] * 0.02, P["eps"] + 0.015,
            f"stop below ε = {P['eps']:.0%}", color=MUTED, fontsize=7.5,
            va="bottom")
    i = int(len(x) * 0.60)
    ax.text(x[i] * 1.02, min(claimed[i] + 0.03, 1.0),
            "bound the agent claims", color=BLUE, va="bottom", ha="left",
            fontsize=8)
    ax.text(x[-1] * 0.025, 0.10, "share truly missing", color="#a63c10",
            fontsize=8, va="center")
    if r["certified"]:
        ax.plot([x[-1]], [claimed[-1]], "o", color=BLUE, ms=5.5, zorder=5,
                clip_on=False)
        ax.annotate(f"stops, claiming\nat most {claimed[-1]:.0%} missing"
                    f"\n(truth: {unseen[-1]:.1%})",
                    (x[-1], claimed[-1]), xytext=(x[-1] * 0.985, 0.27),
                    ha="right", va="center", fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                    shrinkB=4))
    _pct(ax.yaxis)
    ax.set_xlabel("pages read by the agent")
    ax.set_ylabel("citing papers still missing")
    ax.set_title("One run, page by page")


def panel_all_runs(ax, A) -> None:
    by, runs = _steps_of(A), A["runs"]
    a = max(0.10, min(0.6, 9 / max(len(runs), 1)))
    for r in runs:
        s = by[r["run"]]
        x = [100 * p["step"] / s[-1]["step"] for p in s]
        ax.plot(x, [p["claimed"] for p in s], color=BLUE, lw=0.7, alpha=a)
        unseen = [p["unseen"] for p in s]
        below = [p["claimed"] < p["unseen"] for p in s]
        if not any(below):
            ax.plot(x, unseen, color=ORANGE, lw=0.7, alpha=a)
            continue
        # a failed run keeps its place among the true shares, but can be
        # followed: a thin line that turns red where the bound is below it
        ax.plot(x, unseen, color=ORANGE, lw=0.8, alpha=0.75, zorder=4)
        ax.plot(x, [u if b else math.nan for u, b in zip(unseen, below)],
                color=RED, lw=1.3, solid_capstyle="butt", zorder=6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.06)
    ax.text(61, 1.015, "claimed bounds", color=BLUE, fontsize=8, ha="left",
            va="bottom")
    ax.text(2.5, 0.10, "true missing shares", color="#a63c10", fontsize=8,
            va="center")
    t = A["summary"]["theorem"]
    ax.text(55, 0.60, f"bound below\nthe truth in\n{t['runs_crossed']} of "
            f"{t['runs']} runs", ha="center", va="center", fontsize=8,
            fontweight="bold",
            color=RED if t["runs_crossed"] else INK)
    _pct(ax.yaxis)
    ax.set_xlabel("progress of the run (% of its pages)")
    ax.set_ylabel("citing papers still missing")
    ax.set_title(f"All {t['runs']} runs")


def _main_stops(A) -> list[tuple[dict, dict]]:
    """(run, its stop at the live epsilon) for every certified stop."""
    return [(r, s) for r in A["runs"] for s in r["stops"]
            if s["eps"] == A["P"]["eps"] and s["certified"]]


def panel_delivered(ax, A) -> None:
    eps, pairs = A["P"]["eps"], _main_stops(A)
    by: dict[str, list[float]] = {}
    for r, s in pairs:
        by.setdefault(short_field(r["field"]), []).append(s["recall"])
    rows = sorted(by, key=lambda f: (len(by[f]), f))
    ax.axvspan(0, 1 - eps, color=PALE, lw=0)
    ax.axvline(1 - eps, color=BLUE, lw=1.8)
    for y, f in enumerate(rows):
        ax.plot([0, 1], [y, y], color=GRID, lw=0.6, zorder=0)
        v = by[f]
        for i, rec in enumerate(sorted(v)):
            off = 0 if len(v) == 1 else 0.44 * (i / (len(v) - 1) - 0.5)
            ax.plot([rec], [y + off], "o", ms=3.4, mew=0.5, mec="white",
                    color=RED if rec < 1 - eps else ORANGE, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{f} ({len(by[f])})" for f in rows],
                       fontsize=7.5 if len(rows) <= 14 else 7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.015)
    ax.set_ylim(-0.7, max(len(rows), 1) - 0.3 + 1.3)
    top = len(rows) + 0.15
    ax.text((1 - eps) / 2, top, "guarantee\nbroken", color=RED, ha="center",
            va="center", fontsize=7.5)
    ax.text(1 - eps + 0.015, top, "promised", color=BLUE, ha="left",
            va="center", fontsize=7.5)
    ax.text(1.0, top, "found", color="#a63c10", ha="right", va="center",
            fontsize=7.5)
    _pct(ax.xaxis)
    ax.set_xlabel("share of true citing papers found (recall)")
    ax.set_title(f"At {len(pairs)} certified stops")


def panel_confidence(ax, A) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    d = A["P"]["delta_m"]
    x, y, k = [], [], 0
    for n, r in enumerate(A["runs"], start=1):   # in the order they were run
        k += r["crossed"]
        x.append(n)
        y.append(cp_upper(k, n))
    ax.axhspan(1e-3, d, color="#e9f1fb", lw=0)
    ax.axhline(d, color=BLUE, lw=1.2, ls=(0, (4, 3)))
    ax.plot(x, y, color=INK, lw=1.8)
    ax.plot([x[-1]], [y[-1]], "o", color=INK, ms=5, zorder=4, clip_on=False)
    ax.annotate(f"{y[-1]:.1%} after {x[-1]} runs", (x[-1], y[-1]),
                xytext=(0, 36), textcoords="offset points", ha="right",
                fontsize=8.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                shrinkA=1, shrinkB=4))
    ax.set_yscale("log")
    ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
    ax.set_ylim(min(0.012, y[-1] / 1.8), 1.15)
    ax.set_xlim(0, x[-1] * 1.04)
    ax.text(x[-1] * 0.02, d * 0.93, f"allowed by the theorem (δ = {d:.0%})",
            color=BLUE, fontsize=7.5, va="top")
    ax.set_xlabel("runs graded")
    ax.set_ylabel("failure rate, at most")
    ax.set_title("What we can rule out (95% confidence)")


# ---- figures -----------------------------------------------------------------
def fig_main(A):
    import matplotlib.pyplot as plt
    n_fields = len({r["field"] for r, _s in _main_stops(A)})
    h2 = max(2.3, 0.145 * n_fields + 0.75)
    fig = plt.figure(figsize=(PAGE, 2.45 + h2 + 0.75), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.08, wspace=0.04,
                                hspace=0.05)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.45, h2])
    axes = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1)]
    for ax, panel, letter in zip(axes, (panel_one_run, panel_all_runs,
                                        panel_delivered, panel_confidence),
                                 "abcd"):
        panel(ax, A)
        ax.annotate(letter, (0, 1), xycoords="axes fraction",
                    xytext=(-16, 7), textcoords="offset points",
                    fontsize=10, fontweight="bold", va="bottom", ha="right")
    _stamp(fig, A)
    return fig


def fig_single(A, panel, size=(3.4, 2.6)):
    """One panel on its own, at one-column width."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    panel(ax, A)
    _stamp(fig, A)
    return fig


def panel_margin(ax, A) -> None:
    """How close the truth ever came to the bound. 100% would be a bound
    that was only just true."""
    v = [100 * r["allowance_used"] for r in A["runs"]]
    top = max(105.0, 5 * math.ceil(max(v) / 5) + 5)
    ax.axvspan(100, top, color=PALE, lw=0)
    ax.axvline(100, color=RED, lw=1.4)
    ax.hist(v, bins=[2.5 * i for i in range(int(top / 2.5) + 1)],
            color=ORANGE, rwidth=0.86)
    ax.set_xlim(0, top)
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi * 1.12)
    ax.text(98.5, hi * 1.04, "guarantee would break", color=RED, ha="right",
            fontsize=7.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x:.0f}%"))
    ax.set_xlabel("largest share of the bound ever used in a run\n"
                  "(truly missing ÷ claimed)")
    ax.set_ylabel("runs")
    ax.set_title("Safety margin")


def panel_size(ax, A) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    eps = A["P"]["eps"]
    ax.axhspan(0, 1 - eps, color=PALE, lw=0)
    ax.axhline(1 - eps, color=BLUE, lw=1.6)
    for rows, cert, label, kw in (
            (A["runs"], 1, "certified", dict(marker="o", color=ORANGE)),
            (A["runs"], 0, "not certified", dict(marker="o", mfc="white",
                                                 color=ORANGE)),
            (A["prior"], None, "earlier cohorts", dict(marker="^", mfc="white",
                                                       color=MUTED))):
        pts = [r for r in rows if cert is None or r["certified"] == cert]
        if pts:
            ax.plot([r["n_truth"] for r in pts], [r["recall"] for r in pts],
                    ls="", ms=4, mew=0.9, label=f"{label} ({len(pts)})", **kw)
    ax.set_xscale("log")
    xs = [r["n_truth"] for r in A["runs"] + A["prior"]]
    ticks = [t for t in (100, 200, 500, 1000, 2000, 3000, 5000, 10000, 20000,
                         30000, 50000, 100000) if min(xs) / 1.6 <= t <= max(xs) * 1.6]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _p: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_ylim(0, 1.05)
    _pct(ax.yaxis)
    ax.text(min(xs), 1 - eps - 0.03, "promised by a certificate", color=BLUE,
            fontsize=7.5, va="top")
    ax.set_xlabel("size of the task (true citing papers)")
    ax.set_ylabel("share found (recall)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.02), handletextpad=0.2)
    ax.set_title("Recall by paper size")


def fig_support(A):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06)
    for ax, panel, letter in zip(axes, (panel_margin, panel_size), "ab"):
        panel(ax, A)
        ax.annotate(letter, (0, 1), xycoords="axes fraction",
                    xytext=(-16, 7), textcoords="offset points",
                    fontsize=10, fontweight="bold", va="bottom", ha="right")
    _stamp(fig, A)
    return fig


# ---- words, computed from the data -------------------------------------------
def verdict(A) -> str:
    """The pre-registered reading (prereg §8) in plain words."""
    s, d = A["summary"], A["P"]["delta_m"]
    t = s["theorem"]
    c = next(x for x in s["stops"] if x["eps"] == A["P"]["eps"])
    if s["interim"]:
        return ("Interim numbers: the cohort is not complete, so no "
                "conclusion is drawn.")
    parts = []
    if t["runs_crossed"] == 0:
        parts.append(
            f"In all {t['runs']} runs the claimed bound stayed above the true "
            "missing share at every single step. With 95% confidence the "
            f"bound fails in at most {t['rate_upper95']:.1%} of runs; the "
            f"theorem allows {d:.0%}.")
    else:
        parts.append(
            f"The bound fell below the true missing share in "
            f"{t['runs_crossed']} of {t['runs']} runs (95% upper limit on the "
            f"failure rate {t['rate_upper95']:.1%}; the theorem allows "
            f"{d:.0%}).")
    if c["certified"]:
        parts.append(
            f"{c['certified']} runs ended with a certificate that promised at "
            f"least {c['promised_recall']:.0%} recall. "
            + (f"Every one kept it, and the worst reached "
               f"{c['min_recall']:.0%}."
               if not c["violations"] else
               f"{c['violations']} of them broke it."))
    # a failure rate below delta is what the theorem claims: some failures
    # are allowed, as long as the limit stays below it (prereg §8)
    ok = (t["rate_upper95"] or 1) < d
    seen = [x for x in s.get("extensions", []) if x["results_seen"]]
    if seen:
        parts.append(f"Note: the cohort was enlarged from "
                     f"{seen[0]['from_papers']} papers after results had been "
                     "shown; this has to be reported.")
    head = "SUPPORTED" if ok else \
        "SUPPORTED, but with too few runs for the 5% level" \
        if t["runs_crossed"] == 0 else "NOT CLEARLY SUPPORTED"
    return f"{head}. " + " ".join(parts)


def caption_main(A) -> str:
    """A ready-to-edit caption for the main figure."""
    P, s, r = A["P"], A["summary"], example_run(A)
    t = s["theorem"]
    c = next(x for x in s["stops"] if x["eps"] == P["eps"])
    first = ("The anytime-valid bound held in every run."
             if not t["runs_crossed"] else
             f"The anytime-valid bound failed in {t['runs_crossed']} of "
             f"{t['runs']} runs.")
    return (
        f"{first} The agent collects the papers that cite a target paper and "
        "is graded against OpenCitations, which it cannot access. (a) One "
        f"run ({r['title']}; {r['n_truth']:,} citing papers), chosen as the "
        "certified run with the median final bound. Blue is the bound "
        "Û + ψ the agent can compute, orange the share it has in "
        "fact not found; it stops when the bound falls below "
        f"ε = {P['eps']} and no search looks promising. (b) The same two "
        f"curves for all {t['runs']} runs, including the "
        f"{t['runs'] - c['certified']} that ended without a certificate. "
        f"(c) Recall at each of the {c['certified']} certified stops, one dot "
        "per target paper, by research field (number of papers in brackets); "
        f"the line is the promised recall 1 − ε = "
        f"{1 - P['eps']:.0%}. (d) Exact one-sided 95% Clopper–Pearson "
        "upper limit on the probability that the bound fails anywhere in a "
        "run, as runs accumulate in the pre-registered order; the unit is the "
        "run.")
