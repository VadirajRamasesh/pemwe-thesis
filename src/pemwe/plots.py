"""Plots after step 8: Vadi chose proposals 1, 2, 3 and 6 (DECISIONS.md, "Proposals: plots").

Run it with:  python -m pemwe.plots   (after python -m pemwe.compare)
It reads truth.parquet, forecast_fits.parquet, scores.parquet and miss_by_part.parquet and writes PDF and PNG
files to figures/ (kept in git):
- fig1_v_forecasts: V over time, one panel per cut-off: the truth check-ups (used, and left out), the four models'
  forecasts with their 90 % bands, and the split forecast (no band), from the cut-off to 13,600 h.
- fig2_part_forecasts: the same for resistance (top) and catalyst + rest (bottom), the four models with their
  bands; the model the split forecast takes for each part is drawn thicker. Each row shows the truth's range
  +- 60 mV; a line that leaves it gives its value at 13,600 h in its label.
- fig3_miss_by_part: the end miss (12,600 to 13,600 h) of resistance (solid bar) and catalyst + rest (hatched
  bar) for each forecast of V, and V's end miss (their sum, diamond), one panel per cut-off.
- fig6_band_coverage: the share of used truth check-ups inside the 90 % band, per part, model and cut-off,
  against the 90 % it should be. The split forecast has no band, so it is not in this plot.
Each model has the same colour in every plot (MODEL_COLOURS: the first five slots, in their fixed order, of the
reference palette of the dataviz guidance, checked with its validator for a white background). Four of the five
are below 3:1 contrast on white, so every plot also names the models in text (line labels, axis labels).
Development evidence (R1).
"""
import matplotlib

matplotlib.use("Agg")  # files only, no screen
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from pemwe import config, forecast, score  # noqa: E402

MODEL_COLOURS = {"straight": "#257de0", "flat": "#f47230", "log": "#00b894", "later_half": "#f2a600",
                 "split": "#ee7fac"}
MODEL_NAMES = {"straight": "straight (main)", "flat": "flat (reference)", "log": "log", "later_half": "later half",
               "split": "split forecast"}
PART_NAMES = {"V": "V", "resistance": "resistance", "catalyst_rest": "catalyst + rest",
              "catalyst_3c": "catalyst on its own (noisy, R3)"}
INK, INK_2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f0f0f0"
CUTOFF_MARKERS = {1000: "o", 2000: "s", 5000: "^"}
PART_WINDOW_V = 0.060  # fig 2: the truth's range +- 60 mV
LABEL_X_H = (14_300.0, 14_450.0)  # line labels: leader from 13,600 h to the first x, text at the second
X_TICKS_H = [0, 4_000, 8_000, 12_000]
GRID_POINTS = 300
FIGURES = ["fig1_v_forecasts", "fig2_part_forecasts", "fig3_miss_by_part", "fig6_band_coverage"]
STYLE = {"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
         "axes.titlesize": 10, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
         "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "text.color": INK, "pdf.fonttype": 42}


def curve(fit: dict, cutoff_h: float) -> pd.DataFrame:
    """A fitted model's forecast and band on a fine time grid from the cut-off to 13,600 h."""
    return forecast.predict(fit, np.linspace(cutoff_h, config.T_CLEAN_MAX_H, GRID_POINTS))


def curves(fits: pd.DataFrame, part: str, cutoff_h: float) -> dict:
    """model -> curve for one part and cut-off; for V also the split forecast (no band). No fit, no curve."""
    f = fits[(fits["part"] == part) & (fits["cutoff_h"] == cutoff_h)].set_index("model")
    out = {m: curve({**f.loc[m].to_dict(), "model": m}, cutoff_h) for m in forecast.MODELS if np.isfinite(f.loc[m, "a"])}
    if part == "V":
        pieces = []
        for p, m in forecast.SPLIT.items():
            g = fits[(fits["part"] == p) & (fits["cutoff_h"] == cutoff_h) & (fits["model"] == m)]
            if len(g) != 1 or not np.isfinite(g["a"].iloc[0]):
                return out  # Q1: no split forecast without both models
            pieces.append(curve(g.iloc[0].to_dict(), cutoff_h)["forecast"].to_numpy())
        t = np.linspace(cutoff_h, config.T_CLEAN_MAX_H, GRID_POINTS)
        out["split"] = pd.DataFrame({"t": t, "forecast": config.E_REV_V + pieces[0] + pieces[1],
                                     "low": np.nan, "high": np.nan})
    return out


def spread(y, gap: float, lo: float = -np.inf, hi: float = np.inf, key=None) -> np.ndarray:
    """Label heights: the line ends y, moved apart to at least `gap` and kept between lo and hi (as far as they
    fit), in the order of key (default y; for lines that leave the panel, their true end value)."""
    y = np.asarray(y, dtype=float)
    order = np.argsort(y if key is None else np.asarray(key, dtype=float), kind="stable")
    out = y[order].copy()
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gap)
    out += (y[order] - out).mean()
    if out[-1] > hi:
        out -= out[-1] - hi
    if out[0] < lo:
        out += lo - out[0]
    res = np.empty_like(out)
    res[order] = out
    return res


def _thousands(ax) -> None:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))


def _forecast_panel(ax, truth, part, cutoff_h, cs, highlight=None, ylim=None) -> None:
    """Truth, end window, cut-off, bands, lines and labelled line ends in one panel (figs 1 and 2)."""
    ax.axvspan(score.END_FROM_H, config.T_CLEAN_MAX_H, color=SHADE, zorder=0, lw=0)
    ax.axvline(cutoff_h, color=INK_2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    used, left_out = truth[truth["use"]], truth[~truth["use"]]
    ax.scatter(used["t"], used[part], s=6, color=INK, lw=0, zorder=4)
    ax.scatter(left_out["t"], left_out[part], s=9, facecolors="none", edgecolors=INK_2, lw=0.6, zorder=4)
    for m, c in cs.items():
        if c["low"].notna().all():
            ax.fill_between(c["t"], c["low"], c["high"], color=MODEL_COLOURS[m], alpha=0.14, lw=0, zorder=2,
                            gid=f"model:{m}")
        lw = 2.6 if m == highlight else (1.2 if highlight else 1.6)
        ax.plot(c["t"], c["forecast"], color=MODEL_COLOURS[m], lw=lw, zorder=3, gid=f"model:{m}",
                solid_capstyle="round")
    if ylim is not None:
        ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    ends = np.array([c["forecast"].iloc[-1] for c in cs.values()])
    edge = 0.03 * (hi - lo)
    inside = np.clip(ends, lo + edge, hi - edge)
    ys = spread(inside, 0.055 * (hi - lo), lo + edge, hi - edge, key=ends)
    for (m, c), y_end, y_in, y_lab in zip(cs.items(), ends, inside, ys):
        ax.plot([config.T_CLEAN_MAX_H, LABEL_X_H[0]], [y_in, y_lab], color=MODEL_COLOURS[m], lw=1.0,
                clip_on=False, zorder=3, gid=f"model:{m}")
        text = MODEL_NAMES[m] + (" (split)" if m == highlight else "")
        if y_end != y_in:
            text += f" {'↑' if y_end > y_in else '↓'} {y_end:.3f} V"
        ax.text(LABEL_X_H[1], y_lab, text, va="center", ha="left", fontsize=7.5, color=INK, clip_on=False)
    ax.set_xlim(0, config.T_CLEAN_MAX_H)
    ax.set_xticks(X_TICKS_H)
    ax.set_title(f"cut-off {cutoff_h:,.0f} h", loc="left")
    _thousands(ax)


def _legend_items(with_split: bool) -> list:
    items = [Line2D([], [], color=MODEL_COLOURS[m], lw=1.8, label=MODEL_NAMES[m]) for m in forecast.MODELS]
    if with_split:
        items.append(Line2D([], [], color=MODEL_COLOURS["split"], lw=1.8, label=MODEL_NAMES["split"] + " (no band)"))
    return items + [Line2D([], [], ls="", marker="o", ms=3, color=INK, label="truth check-up, used"),
                    Line2D([], [], ls="", marker="o", ms=4, mfc="none", mec=INK_2, label="truth check-up, left out"),
                    Patch(color=INK_2, alpha=0.14, label="90 % band"),
                    Patch(color=SHADE, label="end window (12,600 to 13,600 h)"),
                    Line2D([], [], color=INK_2, lw=1.0, ls=(0, (4, 3)), label="cut-off")]


def fig_v_forecasts(truth: pd.DataFrame, fits: pd.DataFrame):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(config.CUTOFFS_H), figsize=(13.5, 4.6), sharey=True)
        for ax, cutoff_h in zip(axes, config.CUTOFFS_H):
            _forecast_panel(ax, truth, "V", cutoff_h, curves(fits, "V", cutoff_h))
            ax.set_xlabel("time (h)")
        axes[0].set_ylabel("V at 3 A/cm² (V)")
        fig.suptitle("Forecasts of the cell voltage V from 1,000, 2,000 and 5,000 h", x=0.01, ha="left",
                     fontsize=12)
        fig.text(0.01, 0.905, "Technique 5 check-up means; the 1.18 V + parts split at 80 °C. "
                 "Development evidence (TEST_RULES.md, R1).", color=INK_2, fontsize=8.5)
        fig.legend(handles=_legend_items(True), loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0))
        fig.subplots_adjust(left=0.06, right=0.88, top=0.84, bottom=0.25, wspace=0.55)
    return fig


def fig_part_forecasts(truth: pd.DataFrame, fits: pd.DataFrame):
    parts = list(forecast.SPLIT)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(parts), len(config.CUTOFFS_H), figsize=(14, 8.2), sharey="row")
        for row, part in zip(axes, parts):
            used = truth.loc[truth["use"], part]
            ylim = (used.min() - PART_WINDOW_V, used.max() + PART_WINDOW_V)
            for ax, cutoff_h in zip(row, config.CUTOFFS_H):
                _forecast_panel(ax, truth, part, cutoff_h, curves(fits, part, cutoff_h),
                                highlight=forecast.SPLIT[part], ylim=ylim)
            row[0].set_ylabel(f"{PART_NAMES[part]} at 3 A/cm² (V)")
        for ax in axes[-1]:
            ax.set_xlabel("time (h)")
        fig.suptitle("Forecasts of the two parts: resistance and catalyst + rest", x=0.01, ha="left", fontsize=12)
        fig.text(0.01, 0.935, "Thick line: the model the split forecast takes for that part. Each row shows the "
                 "truth's range ± 60 mV; a line that leaves it gives its value at 13,600 h. "
                 "Development evidence (R1).", color=INK_2, fontsize=8.5)
        fig.legend(handles=_legend_items(False), loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0))
        fig.subplots_adjust(left=0.06, right=0.86, top=0.90, bottom=0.12, wspace=0.75, hspace=0.32)
    return fig


def fig_miss_by_part(miss: pd.DataFrame):
    models = list(forecast.MODELS) + ["split"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(config.CUTOFFS_H), figsize=(13, 4.8), sharey=True)
        x = np.arange(len(models))
        for ax, cutoff_h in zip(axes, config.CUTOFFS_H):
            m = miss[miss["cutoff_h"] == cutoff_h].set_index("model").reindex(models)
            ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
            for k, model in enumerate(models):
                col = MODEL_COLOURS[model]
                r, c, v = m.loc[model, ["end_miss_resistance_mV", "end_miss_catalyst_rest_mV", "end_miss_V_mV"]]
                ax.bar(k - 0.19, r, width=0.36, color=col, edgecolor="white", lw=1.0, zorder=2, gid=f"model:{model}")
                bar = ax.bar(k + 0.19, c, width=0.36, color=col, alpha=0.35, edgecolor="white", lw=1.0,
                             hatch="////", zorder=2, gid=f"model:{model}")[0]
                bar.set_hatchcolor(col)
                ax.plot(k, v, marker="D", ms=6.5, color=INK, mec="white", mew=1.5, zorder=4)
            ax.set_xticks(x, [MODEL_NAMES[mm] for mm in models], rotation=30, ha="right")
            ax.grid(axis="x", visible=False)
            ax.set_title(f"cut-off {cutoff_h:,.0f} h", loc="left")
        axes[0].set_ylabel("end miss, 12,600 to 13,600 h (mV)\nforecast − truth")
        fig.suptitle("Which part carries the miss of V: end miss of each forecast of V and of its two parts",
                     x=0.01, ha="left", fontsize=12)
        fig.text(0.01, 0.905, "V = 1.18 V + resistance + catalyst + rest, so the two bars add up to the diamond. "
                 "Development evidence (R1).", color=INK_2, fontsize=8.5)
        legend = [Patch(facecolor=INK_2, label="resistance"),
                  Patch(facecolor=(0.4, 0.4, 0.4, 0.35), hatch="////", edgecolor="white", label="catalyst + rest"),
                  Line2D([], [], ls="", marker="D", ms=6, color=INK, label="V (the sum)")]
        fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0))
        fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.26, wspace=0.12)
    return fig


def fig_band_coverage(scores: pd.DataFrame):
    models = list(forecast.MODELS)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharey=True)
        for ax, part in zip(axes.flat, score.PARTS):
            s = scores[(scores["part"] == part) & scores["model"].isin(models)].set_index(["model", "cutoff_h"])
            ax.axhline(90, color=INK_2, lw=1.0, ls=(0, (4, 3)), zorder=1)
            for k, model in enumerate(models):
                for d, cutoff_h in zip((-0.22, 0.0, 0.22), config.CUTOFFS_H):
                    ax.plot(k + d, 100 * s.loc[(model, cutoff_h), "coverage"], ls="", marker=CUTOFF_MARKERS[cutoff_h],
                            ms=7, color=MODEL_COLOURS[model], mec="white", mew=1.2, zorder=3, gid=f"model:{model}")
            ax.set_xticks(range(len(models)), [MODEL_NAMES[m] for m in models])
            ax.grid(axis="x", visible=False)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_ylim(-4, 104)
            ax.set_title(PART_NAMES[part], loc="left")
            ax.text(-0.55, 91.5, "90 % (what the band should hold)", ha="left", va="bottom", fontsize=7.5,
                    color=INK_2)
        for ax in axes[:, 0]:
            ax.set_ylabel("truth check-ups inside the 90 % band (%)")
        fig.suptitle("Coverage of the 90 % bands", x=0.01, ha="left", fontsize=12)
        fig.text(0.01, 0.925, "Used technique 5 check-ups after each cut-off, up to 13,600 h. The split forecast has "
                 "no band. Development evidence (R1).", color=INK_2, fontsize=8.5)
        legend = [Line2D([], [], ls="", marker=CUTOFF_MARKERS[c], ms=7, color=INK_2, label=f"cut-off {c:,.0f} h")
                  for c in config.CUTOFFS_H]
        fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0))
        fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.11, hspace=0.32, wspace=0.08)
    return fig


def build_all() -> dict:
    """name -> figure, from the saved outputs of steps 7 and 8."""
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    fits = pd.read_parquet(config.FORECAST_FITS_PARQUET)
    return {"fig1_v_forecasts": fig_v_forecasts(truth, fits),
            "fig2_part_forecasts": fig_part_forecasts(truth, fits),
            "fig3_miss_by_part": fig_miss_by_part(pd.read_parquet(config.MISS_BY_PART_PARQUET)),
            "fig6_band_coverage": fig_band_coverage(pd.read_parquet(config.SCORES_PARQUET))}


def main(out_dir=None) -> None:
    out_dir = config.FIGURES_DIR if out_dir is None else out_dir
    out_dir.mkdir(exist_ok=True)
    for name, fig in build_all().items():
        for ext, kw in [("pdf", {}), ("png", {"dpi": 200})]:
            fig.savefig(out_dir / f"{name}.{ext}", **kw, metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)
        print(f"Saved: {out_dir / name}.pdf and .png")


if __name__ == "__main__":
    main()
