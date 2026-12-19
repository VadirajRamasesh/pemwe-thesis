"""Step 5: the recovery after start-stop, and the forecast input on the recovered level.

Run it with:  python -m pemwe.recovery
It reads curves_t.parquet and curves_80.parquet (step 4c) and split_3c.parquet (step 3), and writes:
- recovery.parquet: for each cut-off, cycle and part, r_hat = the median of technique 5 minus technique 3 (same loop
  and cycle) over the pairs available before the cut-off, the number of pairs, and the shift applied.
- forecast_input.parquet: for each cut-off, the split curves available before it, every part at 80 °C (main
  version, constant 1.18 V) and on the recovered level: technique 5 as measured, technique 3 plus that cut-off's
  shift of its cycle (Vadi, step 5: option A, r_hat per cycle, only from pairs available before the cut-off).
- Shift = r_hat for resistance, catalyst_rest and catalyst_3c. Medians do not add up, so the shifts of V and
  rest_3c are built from those three (V: resistance + catalyst_rest; rest_3c: catalyst_rest - catalyst_3c): then
  V = 1.18 + resistance + catalyst_rest and catalyst_3c + rest_3c = catalyst_rest hold on the recovered level too.

Parts: V, resistance, catalyst_rest (catalyst + rest), catalyst_3c and rest_3c (the three-cycle split; empty
until all three curves of the check-up are available before the cut-off). The 80 °C correction of catalyst_3c
and rest_3c is that of catalyst and rest at the same cut-off (the same physical part).
The recovery is reversible within each loop: the next stress brings it back (see DECISIONS.md, step 5).
"""
import numpy as np
import pandas as pd

from pemwe import config, split

CURVE = split.CURVE
PARTS = ["V", "resistance", "catalyst_rest", "catalyst_3c", "rest_3c"]


def parts_at(curves_t: pd.DataFrame, curves_80: pd.DataFrame, split_3c: pd.DataFrame, cutoff_h: float) -> pd.DataFrame:
    """The parts at 80 °C of the curves available before the cut-off (main version), before the recovery shift."""
    c80 = curves_80[curves_80["cutoff_h"] == cutoff_h]
    s3 = split_3c.rename(columns={"available_at": "available_at_3c"})[CURVE + ["available_at_3c", "catalyst_3c", "rest_3c"]]
    d = c80.merge(curves_t[CURVE + ["catalyst", "rest"]], on=CURVE, how="left").merge(s3, on=CURVE, how="left")
    out = d[["cutoff_h"] + CURVE + ["t", "available_at", "available_at_3c", "T_used"]].copy()
    out["V"] = d["V_80"]
    out["resistance"] = d["resistance_80"]
    out["catalyst_rest"] = d["catalyst_80"] + d["rest_80"]
    not_yet = ~(d["available_at_3c"] < cutoff_h)  # check-up not complete before the cut-off (or no three-cycle split)
    out["catalyst_3c"] = (d["catalyst_3c"] - (d["catalyst"] - d["catalyst_80"])).mask(not_yet)
    out["rest_3c"] = (d["rest_3c"] - (d["rest"] - d["rest_80"])).mask(not_yet)
    out["available_at_3c"] = out["available_at_3c"].mask(not_yet)
    flags = ["event_overlap", "first_after_event", "event"]  # as known at this cut-off (step 5b)
    out[flags] = d[flags]
    return out.reset_index(drop=True)


def recovery_pairs(parts: pd.DataFrame) -> pd.DataFrame:
    """Technique 5 minus technique 3 of the same loop and cycle, for every part (empty where either is empty)."""
    m = parts[parts["tech"] == 3].merge(parts[parts["tech"] == 5], on=["loop", "cyc"], suffixes=("_3", "_5"))
    out = m[["loop", "cyc"]].copy()
    out["available_at"] = m[["available_at_3", "available_at_5"]].max(axis=1)
    # the three-cycle difference is final only once both check-ups are complete (empty if either is not)
    out["available_at_3c"] = m[["available_at_3c_3", "available_at_3c_5"]].max(axis=1, skipna=False)
    for part in PARTS:
        out[part] = m[part + "_5"] - m[part + "_3"]
    return out


def recovery_table(parts: pd.DataFrame, cutoff_h: float) -> pd.DataFrame:
    """r_hat per cycle and part: the median recovery of the pairs in `parts` (all available before the cut-off).

    `parts` must be the block of this one cut-off (as parts_at returns it), with one row per curve.
    """
    blocks = parts["cutoff_h"].unique()
    if len(parts) and not (len(blocks) == 1 and blocks[0] == cutoff_h):
        raise ValueError(f"parts must be the block of cut-off {cutoff_h} h only; it holds {sorted(blocks)}")
    if parts.duplicated(CURVE).any():
        raise ValueError("parts holds a curve (tech, loop, cyc) more than once")
    p = recovery_pairs(parts)
    rows = []
    for cyc in range(3):
        g = p[p["cyc"] == cyc]
        med = {part: g[part].median() for part in PARTS}
        shift = {
            "resistance": med["resistance"], "catalyst_rest": med["catalyst_rest"], "catalyst_3c": med["catalyst_3c"],
            "V": med["resistance"] + med["catalyst_rest"], "rest_3c": med["catalyst_rest"] - med["catalyst_3c"],
        }
        for part in PARTS:
            rows.append({"cutoff_h": cutoff_h, "cyc": cyc, "part": part, "r_hat": med[part],
                         "n_pairs": int(g[part].notna().sum()), "shift": shift[part]})
    return pd.DataFrame(rows)


def recovered(parts: pd.DataFrame, r_hat: pd.DataFrame) -> pd.DataFrame:
    """Every part on the recovered level: technique 3 plus the shift of its cycle; technique 5 as measured."""
    out = parts.copy()
    out["shifted"] = out["tech"] == 3
    for part in PARTS:
        shift = out["cyc"].map(r_hat[r_hat["part"] == part].set_index("cyc")["shift"])
        out.loc[out["shifted"], part] = out.loc[out["shifted"], part] + shift[out["shifted"]]
    return out


def build(curves_t: pd.DataFrame, curves_80: pd.DataFrame, split_3c: pd.DataFrame):
    """The r_hat table and the forecast input, for every cut-off in curves_80 (whatever list steps 4b and 4c were
    built for; step 9b). Each cut-off is built on its own, so adding cut-offs never changes another's rows."""
    tables, inputs = [], []
    for cut in sorted(curves_80["cutoff_h"].unique()):
        parts = parts_at(curves_t, curves_80, split_3c, cut)
        r_hat = recovery_table(parts, cut)
        tables.append(r_hat)
        inputs.append(recovered(parts, r_hat))
    return pd.concat(tables, ignore_index=True), pd.concat(inputs, ignore_index=True)


def check_15dec(curves_t: pd.DataFrame) -> dict:
    """The recovery check of 15 Dec 2026 (CLAUDE.md): technique 5 minus technique 3, same loop and cycle, 3 A/cm²,
    split curves with t < 13,600 h, measured values (no 80 °C correction, no shift)."""
    c = curves_t[(curves_t["reason"] == "ok")]
    m = c[c["tech"] == 3].merge(c[c["tech"] == 5], on=["loop", "cyc"], suffixes=("_3", "_5"))
    m = m[m["t_3"] < config.T_CLEAN_MAX_H]
    dv = 1000 * (m["V_5"] - m["V_3"])
    per_loop = dv.groupby(m["loop"]).mean()
    return {
        "n_pairs": len(m), "n_loops": int(m["loop"].nunique()),
        "median_dV_mV": float(dv.median()),
        "loops_lower": int((per_loop < 0).sum()),
        "median_dres_mV": float((1000 * (m["resistance_5"] - m["resistance_3"])).median()),
        "median_dT_K": float((m["T_5"] - m["T_3"]).median()),
    }


def main() -> None:
    print("Reading the outputs of steps 3 and 4c ...")
    curves_t = pd.read_parquet(config.CURVES_T_PARQUET)
    curves_80 = pd.read_parquet(config.CURVES_80_PARQUET)
    split_3c = pd.read_parquet(config.SPLIT_3C_PARQUET)
    r_hat, forecast_input = build(curves_t, curves_80, split_3c)
    r_hat.to_parquet(config.RECOVERY_PARQUET, index=False)
    forecast_input.to_parquet(config.FORECAST_INPUT_PARQUET, index=False)

    k = check_15dec(curves_t)
    print(f"15 Dec check (3 A/cm2, technique 5 - technique 3, t < 13,600 h: by t, historical): {k['n_pairs']} pairs in {k['n_loops']} loops; "
          f"median {k['median_dV_mV']:+.2f} mV (then -2.9); lower in {k['loops_lower']} of {k['n_loops']} loops (then 247 of 258); "
          f"resistance {k['median_dres_mV']:+.2f} mV (then about -0.8); temperature {k['median_dT_K']:+.2f} K (then 0.04)")
    show = r_hat.assign(r_hat_mV=1000 * r_hat["r_hat"]).pivot_table(index=["cutoff_h", "part"], columns="cyc", values="r_hat_mV")
    show.columns = [f"cycle {c}" for c in show.columns]
    n = r_hat.pivot_table(index=["cutoff_h", "part"], columns="cyc", values="n_pairs")
    show["pairs (cycle 0, 1, 2)"] = n.astype(int).astype(str).agg(", ".join, axis=1)
    print("r_hat, recovery per cycle (mV; parts at 80 C, main version; pairs available before each cut-off):")
    print(show.round(2).to_string())
    for part in ["V", "rest_3c"]:
        d = 1000 * (r_hat.loc[r_hat["part"] == part, "shift"] - r_hat.loc[r_hat["part"] == part, "r_hat"])
        print(f"  shift applied to {part} minus its own median: {d.min():+.2f} to {d.max():+.2f} mV")
    print("Rows in forecast_input per cut-off:", forecast_input.groupby("cutoff_h").size().to_dict())
    print(f"Saved: {config.RECOVERY_PARQUET} and {config.FORECAST_INPUT_PARQUET.name}")


if __name__ == "__main__":
    main()
