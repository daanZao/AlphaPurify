"""Regression tests for GTJA191 research bridge minimal patches F1-F4 and public IC entries E1/E2.

Can run either under pytest or directly with a Python 3.11 interpreter (no pytest required):
    python tests/test_gtja191_bridge_patches.py
"""
import math
import os
import sys
import tempfile

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from polars.testing import assert_frame_equal
from scipy import stats as scipy_stats

import plotly.io as pio
pio.show = lambda *a, **k: None

from alphapurify import FactorAnalyzer, ResearchConfig


# Panel constants identical to #399 probe_2_t2_open_handcheck.py (15 business days, 4 symbols).
DATES = pd.date_range("2026-01-05", periods=15, freq="B")
SYMS = ["A", "B", "C", "D"]
OPENS = {
    "A": [10.0, 12.0, 11.0, 15.0, 14.0, 18.0, 16.0, 20.0, 19.0, 24.0, 22.0, 28.0, 26.0, 30.0, 29.0],
    "B": [30.0, 28.0, 27.0, 25.0, 26.0, 24.0, 23.0, 21.0, 22.0, 20.0, 18.0, 19.0, 17.0, 16.0, 15.0],
    "C": [20.0, 21.0, 20.0, 22.0, 21.0, 23.0, 22.0, 24.0, 23.0, 25.0, 24.0, 26.0, 25.0, 27.0, 26.0],
    "D": [15.0, 15.0, 18.0, 12.0, 20.0, 10.0, 22.0, 14.0, 25.0, 15.0, 28.0, 12.0, 30.0, 18.0, 33.0],
}


def raw_fac(sym, t):
    si = SYMS.index(sym)
    base = {"A": 40.0, "B": 30.0, "C": 20.0, "D": 10.0}
    return base[SYMS[(si + t) % 4]] + 0.1 * si


def make_panel():
    rows = []
    for t, dt in enumerate(DATES):
        for sym in SYMS:
            rows.append({"trade_date": dt, "symbol": sym, "open": float(OPENS[sym][t]), "f": raw_fac(sym, t)})
    return pd.DataFrame(rows)


def base_research_cfg(**overrides):
    cfg = dict(
        rebalance_periods=(2,),
        return_horizons=(1,),
        bins=3,
        fac_shift=1,
        base_rate=0.02,
        fee_rate=0.0,
        slippage_rate=0.0,
        tax_rate=0.0,
        tax_rate_direction="sell",
        overnight="on",
    )
    cfg.update(overrides)
    return cfg


def write_arrow(df, path):
    at = df.to_arrow()
    with pa.OSFile(path, "wb") as sink:
        writer = pa.RecordBatchFileWriter(sink, at.schema)
        writer.write_table(at)
        writer.close()


def assert_horizon_results_equal(a, b):
    assert a[0] == b[0]
    assert_frame_equal(a[1], b[1], check_exact=True)
    assert a[2] == b[2] or (math.isnan(a[2]) and math.isnan(b[2]))
    assert a[3].keys() == b[3].keys()
    for k in a[3]:
        va, vb = a[3][k], a[3][k]
        assert va == vb or (va is not None and math.isnan(va) and math.isnan(vb))
    assert a[4] == b[4] or (math.isnan(a[4]) and math.isnan(b[4]))
    assert_frame_equal(a[5], b[5], check_exact=True)
    assert_frame_equal(a[6], b[6], check_exact=True)


def test_f1_research_config_scalar_and_tuple():
    default_cfg = ResearchConfig()
    assert default_cfg.base_rate == 0.02 and not isinstance(default_cfg.base_rate, tuple)
    assert default_cfg.fee_rate == 0.0003 and default_cfg.slippage_rate == 0.001
    assert default_cfg.tax_rate == 0.0 and default_cfg.tax_rate_direction == "sell"

    panel = make_panel()
    fa_scalar = FactorAnalyzer(
        panel, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(base_rate=0.02, tax_rate_direction="sell"),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    assert fa_scalar.tax_rate_direction == "sell" and fa_scalar.base_rate == 0.02
    fa_scalar.run()

    fa_tuple = FactorAnalyzer(
        panel, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(
            rebalance_periods=(2,), base_rate=(0.02,), fee_rate=(0.0,),
            slippage_rate=(0.0,), tax_rate=(0.0,), tax_rate_direction=("sell",),
        ),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa_tuple.run()
    for c in fa_scalar.returns_dict[2].columns:
        if c != "trade_date":
            assert np.allclose(
                fa_scalar.returns_dict[2][c].to_numpy(),
                fa_tuple.returns_dict[2][c].to_numpy(),
                equal_nan=True,
            )


def test_f2_all_win_pl_nan_no_crash():
    def small_run(px_dict, f_dict):
        n = len(next(iter(px_dict.values())))
        dts = pd.date_range("2026-01-05", periods=n, freq="B")
        df = pd.DataFrame([
            {"trade_date": dt, "symbol": s, "p": px_dict[s][t], "f": f_dict[s][t]}
            for s in px_dict for t, dt in enumerate(dts)
        ])
        fa = FactorAnalyzer(
            df, "trade_date", "symbol", "p", "f",
            research_cfg=dict(
                rebalance_periods=(1,), return_horizons=(1,), bins=4, fac_shift=None,
                base_rate=0.02, fee_rate=0.0, slippage_rate=0.0, tax_rate=0.0, tax_rate_direction="sell",
            ),
            analysis_cfg={"rank_ic": False, "max_workers": 1},
        )
        fa.run()
        return fa

    n_d = 20
    pxA = [100.0 * (1.03 ** t) for t in range(n_d)]
    pxB = [100.0 * (1.02 ** t) for t in range(n_d)]
    pxC = [100.0 * (1.01 ** t) for t in range(n_d)]
    pxD = [100.0 * (1.005 ** t) for t in range(n_d)]
    f_const = {"A": [40.0] * n_d, "B": [30.0] * n_d, "C": [20.0] * n_d, "D": [10.0] * n_d}
    fa_ls = small_run({"A": pxA, "B": pxB, "C": pxC, "D": pxD}, f_const)

    v = 100.0
    pxD2 = [v]
    for t in range(n_d - 1):
        v *= (1.03 if t % 2 == 0 else 0.98)
        pxD2.append(v)
    fa_l = small_run({"A": pxA, "B": pxB, "C": pxC, "D": pxD2}, f_const)

    pxA3 = [100.0]
    for t in range(n_d - 1):
        pxA3.append(pxA3[-1] * (0.96 if t % 2 == 0 else 1.01))
    fa_s = small_run(
        {"A": pxA3, "B": [100.0 * (0.99 ** t) for t in range(n_d)],
         "C": [100.0 * (0.985 ** t) for t in range(n_d)], "D": [100.0 * (0.98 ** t) for t in range(n_d)]},
        f_const,
    )
    assert fa_ls.ls_stats_panel["P/L"].isna().iloc[0]
    assert fa_l.l_stats_panel["P/L"].isna().iloc[0]
    assert fa_s.s_stats_panel["P/L"].isna().iloc[0]


def test_f3_last_row_real_trading_day_and_w_period():
    panel = make_panel()
    fa = FactorAnalyzer(
        panel, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(), analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa.run()
    rd = fa.returns_dict[2]
    assert not rd["trade_date"].isna().any()
    assert len(rd) == 13
    assert pd.Timestamp(rd["trade_date"].iloc[-1]).strftime("%Y-%m-%d") == "2026-01-23"

    fa_w = FactorAnalyzer(
        panel, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(rebalance_periods=("W",)),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa_w.run()
    assert not fa_w.returns_dict["W"]["trade_date"].isna().any()


def test_f4_nan_and_null_excluded_from_top_bin():
    panel = pl.from_pandas(make_panel())
    df_nan = panel.with_columns(
        pl.when((pl.col("symbol") == "B") & (pl.col("trade_date") == DATES[4]))
        .then(pl.lit(float("nan"))).otherwise(pl.col("f")).alias("f")
    )
    fa_nan = FactorAnalyzer(
        df_nan, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(), analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa_nan.run()
    r3 = float(fa_nan.returns_dict[2].iloc[0]["ret_3"])
    assert abs(r3 - (-1.0 / 12.0)) < 1e-12

    # null and NaN in factor must behave identically (both excluded from binning and IC).
    df_null = df_nan.with_columns(pl.col("f").fill_nan(None))
    fa_null = FactorAnalyzer(
        df_null, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(), analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa_null.run()
    pd.testing.assert_frame_equal(
        fa_null.returns_dict[2], fa_nan.returns_dict[2], check_exact=True, check_like=True
    )


def test_e1_rank_ic_matches_pairwise_reference_with_heavy_nan_and_null():
    rng = np.random.default_rng(7)
    n_days, n_syms = 45, 30
    dates = pd.date_range("2026-01-05", periods=n_days, freq="B")
    syms = [f"S{i:03d}" for i in range(n_syms)]
    rows = []
    latent = rng.normal(size=(n_days, n_syms))
    for t, dt in enumerate(dates):
        for i, s in enumerate(syms):
            f_val = latent[t, i] * 2.0 + rng.normal(scale=0.5)
            rows.append({"trade_date": dt, "symbol": s, "open": 50.0 + 0.3 * t + rng.normal(), "f": f_val})
    df = pl.from_pandas(pd.DataFrame(rows)).sort(["symbol", "trade_date"])

    # Inject correlated signal + 25% non-uniform NaN + 10% null on factor.
    df = df.with_columns(
        pl.when(pl.col("symbol") == "S000").then(pl.col("f") * 3.0).otherwise(pl.col("f")).alias("f")
    )
    nan_mask = np.random.default_rng(11).random(df.height) < 0.25
    null_mask = np.random.default_rng(12).random(df.height) < 0.10
    df = df.with_columns(
        pl.when(pl.Series(nan_mask)).then(pl.lit(float("nan")))
        .when(pl.Series(null_mask)).then(None)
        .otherwise(pl.col("f")).alias("f")
    )
    assert df["f"].is_nan().sum() > 100 and df["f"].null_count() > 100

    fa = FactorAnalyzer(
        df, "trade_date", "symbol", "open", "f",
        research_cfg=dict(rebalance_periods=(), return_horizons=(1, 3), bins=3, fac_shift=None, overnight="on"),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    batch = fa.calc_stats_for_horizons()

    for horizon in (1, 3):
        res = batch[horizon]
        ic_df = res[1]
        assert ic_df["rank_ic"].null_count() == 0 and ic_df["rank_ic"].is_nan().sum() == 0

        # Independent pairwise reference: full-grid future return, scipy spearman on valid pairs.
        grid = fa.base_df.fill_nan(None).sort(["symbol", "trade_date"]).with_columns(
            ((pl.col("open").shift(-horizon).over("symbol") / pl.col("open")) - 1).alias("fut_ret")
        )
        expected_rows = []
        for d_key, sub in grid.group_by("trade_date"):
            sub_pd = sub.select(["f", "fut_ret"]).drop_nulls().drop_nans().to_pandas()
            if len(sub_pd) < 2:
                continue
            rho, _ = scipy_stats.spearmanr(sub_pd["f"].to_numpy(), sub_pd["fut_ret"].to_numpy())
            expected_rows.append((d_key[0] if isinstance(d_key, tuple) else d_key, float(rho)))
        expected_rows.sort(key=lambda x: x[0])
        expected_ic = [r[1] for r in expected_rows]

        actual_ic = ic_df["rank_ic"].to_list()
        assert len(actual_ic) == len(expected_ic)
        max_diff = max(abs(a - b) for a, b in zip(actual_ic, expected_ic))
        assert max_diff < 1e-12, f"horizon={horizon} max diff vs pairwise reference = {max_diff}"
        assert abs(res[2] - float(np.mean(expected_ic))) < 1e-12

    # E1 bitwise-unchanged on NaN-free input: fill_nan(None) on clean column is identity.
    clean_df = df.filter(pl.col("f").is_not_null() & ~pl.col("f").is_nan())
    clean_df = clean_df.with_columns(pl.col("f").fill_nan(None))
    assert_frame_equal(clean_df.select("f"), df.filter(pl.col("f").is_not_null() & ~pl.col("f").is_nan()).select("f"))


def test_e2_batch_entry_without_run_and_empty_rebalance_periods():
    panel = make_panel()
    df = pl.from_pandas(panel)
    # Add NaN/null to also exercise E1 through E2.
    df = df.with_columns(
        pl.when((pl.col("symbol") == "B") & (pl.col("trade_date") == DATES[3]))
        .then(pl.lit(float("nan")))
        .when((pl.col("symbol") == "C") & (pl.col("trade_date") == DATES[5]))
        .then(None)
        .otherwise(pl.col("f")).alias("f")
    )
    fa = FactorAnalyzer(
        df, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(rebalance_periods=(), return_horizons=(1, 2, 3)),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    assert not hasattr(fa, "ics_dict")
    default_batch = fa.calc_stats_for_horizons()
    assert set(default_batch.keys()) == {1, 2, 3}

    custom_batch = fa.calc_stats_for_horizons(horizons=(2, 4))
    assert set(custom_batch.keys()) == {2, 4}
    single_batch = fa.calc_stats_for_horizons(horizons=2)
    assert set(single_batch.keys()) == {2}
    assert fa.calc_stats_for_horizons(horizons=()) == {}
    assert_horizon_results_equal(custom_batch[2], single_batch[2])

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "base_df.arrow")
        write_arrow(fa.base_df, path)
        for h, res in default_batch.items():
            assert_horizon_results_equal(res, fa.calc_stats_for_horizon((h, path)))
        assert_horizon_results_equal(custom_batch[4], fa.calc_stats_for_horizon((4, path)))


def test_e2_matches_run_ics_dict_when_rebalance_non_empty():
    panel = make_panel()
    fa = FactorAnalyzer(
        panel, "trade_date", "symbol", "open", "f",
        research_cfg=base_research_cfg(rebalance_periods=(2,), return_horizons=(1, 2)),
        analysis_cfg={"rank_ic": True, "max_workers": 1},
    )
    fa.run()
    batch = fa.calc_stats_for_horizons()
    for h in (1, 2):
        pd.testing.assert_frame_equal(
            batch[h][1].to_pandas().reset_index(drop=True),
            fa.ics_dict[h].reset_index(drop=True),
            check_exact=True,
        )


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\nALL {len(tests)} TESTS PASSED")
