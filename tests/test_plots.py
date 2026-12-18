"""Tests for the plots after step 8: label placement, one colour per model in every plot, and the files written."""
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from pemwe import config, forecast, plots


def test_spread_keeps_order_gap_and_centre():
    y = np.array([1.00, 1.01, 2.00, 1.02])
    got = plots.spread(y, 0.1)
    assert list(np.argsort(got)) == list(np.argsort(y, kind="stable"))
    assert np.diff(np.sort(got)).min() >= 0.1 - 1e-12 and got.mean() == pytest.approx(y.mean())
    assert np.array_equal(plots.spread([1.0, 2.0], 0.1), [1.0, 2.0])  # far enough apart: unchanged


def test_spread_stays_inside_and_orders_by_key():
    got = plots.spread([0.9, 0.9, 0.5], 0.1, lo=0.0, hi=0.9, key=[5.0, 3.0, 0.5])  # two lines off the top
    assert got.max() == pytest.approx(0.9) and got[0] > got[1] > got[2]  # the larger true end value higher


def test_every_model_has_one_colour():
    assert set(plots.MODEL_COLOURS) == set(forecast.MODELS) | {"split"}
    assert len(set(plots.MODEL_COLOURS.values())) == len(plots.MODEL_COLOURS)


needs_outputs = pytest.mark.skipif(
    not all(p.exists() for p in [config.TRUTH_PARQUET, config.FORECAST_FITS_PARQUET, config.SCORES_PARQUET,
                                 config.MISS_BY_PART_PARQUET]),
    reason="run steps 7 and 8 first, up to `python -m pemwe.compare`")


def colour_of(artist):
    if isinstance(artist, Line2D):
        return to_rgb(artist.get_color())
    return tuple(np.asarray(artist.get_facecolor(), dtype=float).reshape(-1, 4)[0][:3])


@needs_outputs
def test_full_same_colour_for_each_model_in_every_plot():
    figs = plots.build_all()
    expected = {"fig1_v_forecasts": set(plots.MODEL_COLOURS), "fig2_part_forecasts": set(forecast.MODELS),
                "fig3_miss_by_part": set(plots.MODEL_COLOURS), "fig6_band_coverage": set(forecast.MODELS)}
    assert list(figs) == plots.FIGURES
    for name, fig in figs.items():
        marked = fig.findobj(lambda a: str(a.get_gid() or "").startswith("model:"))
        seen = {a.get_gid().split(":", 1)[1] for a in marked}
        assert seen == expected[name], name
        for a in marked:
            m = a.get_gid().split(":", 1)[1]
            assert colour_of(a) == pytest.approx(to_rgb(plots.MODEL_COLOURS[m])), (name, m)


@needs_outputs
def test_full_main_writes_pdf_and_png(tmp_path):
    plots.main(out_dir=tmp_path)
    for name in plots.FIGURES:
        assert (tmp_path / f"{name}.pdf").read_bytes()[:5] == b"%PDF-"
        assert (tmp_path / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(list(tmp_path.iterdir())) == 2 * len(plots.FIGURES)
