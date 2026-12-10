"""Tests for examples/energy_balance.py (synthetic data, no record files)."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import energy_balance as eb  # noqa: E402

T0 = pd.Timestamp("2024-07-15 07:00:00")


def _run_power(tau: np.ndarray) -> np.ndarray:
    """Magnet power [MW] of a synthetic run: ramp up, fast step down, ramp down."""
    up = np.clip((tau - 600) / 400, 0, 1) * 20
    step = np.clip((tau - 15000) / 60, 0, 1) * -8
    down = np.clip((tau - 29000) / 300, 0, 1) * -12
    return up + step + down


def _records(offset: float, drift: float, n: int = 30000):
    """Pupitre and pigbrother powers with pigbrother time = pupitre time + lag."""
    k = np.arange(n, dtype=float)
    pup = pd.Series(_run_power(k), index=T0 + pd.to_timedelta(k, unit="s"))
    tau = (k - offset) / (1.0 + drift)  # pupitre time of each pigbrother sample
    pb = pd.Series(_run_power(tau), index=T0 + pd.to_timedelta(k, unit="s"))
    return pb, pup


def test_estimate_clock_recovers_offset_and_drift():
    pb, pup = _records(offset=2.0, drift=1.7e-3)
    offset, drift = eb.estimate_clock(pb, pup, max_lag=120)
    assert offset == pytest.approx(2.0, abs=1.5)
    assert drift == pytest.approx(1.7e-3, abs=1e-4)


def test_estimate_clock_constant_offset_without_drift():
    pb, pup = _records(offset=7.0, drift=0.0)
    offset, drift = eb.estimate_clock(pb, pup, max_lag=120)
    assert offset == pytest.approx(7.0, abs=1.0)
    assert drift == pytest.approx(0.0, abs=2e-5)


def test_estimate_clock_single_transient_gives_no_drift():
    k = np.arange(5000, dtype=float)
    p = np.clip((k - 600) / 400, 0, 1) * 20
    pup = pd.Series(p, index=T0 + pd.to_timedelta(k, unit="s"))
    pb = pup.shift(5)
    offset, drift = eb.estimate_clock(pb, pup, max_lag=120)
    assert offset == pytest.approx(5.0, abs=1.0)
    assert drift == 0.0


def test_to_pupitre_clock_removes_drift():
    pb, pup = _records(offset=2.0, drift=1.7e-3)
    aligned = eb.to_pupitre_clock(pb.to_frame("p"), 2.0, 1.7e-3, T0)
    d = (aligned.p - pup).dropna()
    assert len(d) > 29000
    assert d.abs().max() < 0.1


def _balance_input(ptot: list[float], current: list[float]) -> pd.DataFrame:
    """Merged 1 s frame with every column energy_balance needs."""
    n = len(ptot)
    i = np.asarray(current, dtype=float)
    cols = {"Ptot": ptot, "Pmagnet": i * 0.0}
    for gr, convs in eb.CONVERTERS.items():
        cols[f"Courant_{gr}"] = i
        for a in convs:
            cols[f"Courant_{a}"] = i / 2
            cols[f"Tension_{a}"] = np.where(i > 0, 500.0, 0.0)
            cols.update({f"{a}_p{p}": i / 8 for p in eb.BRIDGES})
    cols.update({tap: np.where(i > 0, 450.0, 0.0) for tap in eb.MAGNET_TAPS.values()})
    cols.update(
        HP1=20.0,
        HP2=20.0,
        BP=4.0,
        Flow1=120.0,
        Flow2=110.0,
        Rpm1=2500.0,
        Rpm2=2500.0,
        Tin1=20.0,
        Tin2=20.5,
        Tout=35.0,
        TAlimout=28.0,
        teb=15.0,
        tsb=25.0,
        debitbrut=1200.0,
    )
    idx = T0 + pd.to_timedelta(np.arange(n), unit="s")
    return pd.DataFrame({k: np.broadcast_to(v, n) for k, v in cols.items()}, index=idx)


def test_p_alim_not_computed_while_ptot_is_not_recorded():
    df = _balance_input(ptot=[0.0, 25.0], current=[0.0, 20000.0])
    wiring = {"GR1": "ALL_internes", "GR2": "ALL_externes"}
    bal = eb.energy_balance(df, wiring, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)
    assert np.isnan(bal.P_alim.iloc[0])  # pumps running, supplies off: no Ptot
    assert bal.P_alim.iloc[1] > 0


WIRING = {"GR1": "ALL_internes", "GR2": "ALL_externes"}


def _loads(df: pd.DataFrame) -> pd.Series:
    """Magnet + busbar + pump power [MW] that Ptot includes."""
    bal = eb.energy_balance(
        df.assign(Ptot=1e3), WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0
    )
    return bal.P_magnet + bal.P_busbar + bal.P_pump_el


def test_p_alim_interpolates_sample_and_hold_ptot():
    df = _balance_input(ptot=[0.0] * 5, current=[10e3, 12e3, 14e3, 14e3, 14e3])
    true_ptot = _loads(df) + 1.0
    held = true_ptot.to_numpy()[[0, 0, 2, 2, 2]]  # new Ptot value every 2 s
    bal = eb.energy_balance(
        df.assign(Ptot=held), WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0
    )
    assert bal.P_alim.to_numpy() == pytest.approx(np.ones(5))
    assert bal.Ptot_pupitre.to_numpy() == pytest.approx(held)  # reported as recorded


def test_p_alim_not_computed_when_ptot_is_below_its_loads():
    df = _balance_input(ptot=[0.0], current=[20000.0])
    df = df.assign(Ptot=_loads(df) - 0.2)
    bal = eb.energy_balance(df, WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)
    assert np.isnan(bal.P_alim.iloc[0])


def test_parse_flow_gain():
    assert eb.parse_flow_gain("h=0.9") == ("H", 0.9)
    assert eb.parse_flow_gain("HX=1.09") == ("HX", 1.09)
    for bad in ("X=1", "H", "H=0", "H=-1", "H=abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            eb.parse_flow_gain(bad)


@pytest.mark.parametrize(
    ("housing", "expected"),
    [("M9", {"H": "Flow1", "B": "Flow2"}), ("M10", {"H": "Flow2", "B": "Flow1"})],
)
def test_flow_probes_per_housing(housing, expected):
    assert eb.flow_probes(housing, T0) == expected


def test_correct_flows_divides_by_meter_gain():
    df = pd.DataFrame({"Flow1": [90.0], "Flow2": [88.0], "debitbrut": [1090.0]})
    out = eb.correct_flows(
        df, {"H": 0.9, "B": 0.88, "HX": 1.09}, {"H": "Flow1", "B": "Flow2"}
    )
    assert out.Flow1.iloc[0] == pytest.approx(100.0)
    assert out.Flow2.iloc[0] == pytest.approx(100.0)
    assert out.debitbrut.iloc[0] == pytest.approx(1000.0)
    assert df.Flow1.iloc[0] == 90.0  # input left untouched


def _fit_run(n: int = 6000) -> pd.DataFrame:
    """Balance-like frame of a short run with known Tout and TAlimout dynamics."""
    k = np.arange(n, dtype=float)
    p_mag = _run_power(k * 5)  # same shape, compressed in time [MW]
    idx = T0 + pd.to_timedelta(k, unit="s")
    tin = 20 + 0.5 * np.sin(k / 900)
    flow = np.full(n, 230.0)  # [l/s]
    p_hyd = np.full(n, 0.4)  # [MW]
    p_alim = np.where(p_mag > 0.5, 0.05 * p_mag, np.nan)  # NaN at power-on
    ptot = np.where(p_mag > 0, p_mag + 1.0, 0.0)
    return pd.DataFrame(
        {
            "Tin": tin,
            "P_magnet": p_mag,
            "P_hyd": p_hyd,
            "P_alim": p_alim,
            "Ptot_pupitre": ptot,
            "flow": flow,
        },
        index=idx,
    )


def test_fit_lag_filter_recovers_parameters():
    bal = _fit_run()
    x = bal.P_magnet.to_numpy()
    fixed = bal.Tin.to_numpy()
    y = eb._shift_filter(fixed + 0.9 * x, 20, 15.0) + 0.5
    fit = eb.fit_lag_filter(y, fixed, [x], np.ones(len(y), bool), offset=True)
    assert fit["delay"] == 20
    assert fit["tau"] == pytest.approx(15.0)
    assert fit["theta"][0] == pytest.approx(0.9, rel=1e-6)
    assert fit["offset"] == pytest.approx(0.5, abs=1e-6)


def test_fit_tout_recovers_common_flow_gain():
    bal = _fit_run()
    rho_q = eb.RHO_CP * bal.flow / 1e3
    rise = (0.89 * bal.P_magnet + bal.P_hyd) * 1e6 / rho_q  # flows read 0.89 x true
    bal["Tout"] = eb._shift_filter((bal.Tin + rise).to_numpy(), 22, 19.0)
    bal["Tout_est"] = bal.Tin + (bal.P_magnet + bal.P_hyd) * 1e6 / rho_q
    fit = eb.fit_tout(bal, bal.flow)
    assert fit["k"] == pytest.approx(0.89, rel=1e-3)
    assert (fit["delay"], fit["tau"]) == (22, pytest.approx(19.0))
    assert fit["rmse"] < 1e-3 < fit["rmse_given"]


def test_fit_talim_recovers_flow_and_offset():
    bal = _fit_run()
    heat = bal.P_alim.where(bal.Ptot_pupitre > 0, 0.0).interpolate().fillna(0.0)
    rise = heat * 1e6 / (eb.RHO_CP * 30e-3)  # 30 l/s
    bal["TAlimout"] = eb._shift_filter((bal.Tin + rise).to_numpy(), 10, 30.0) + 4.8
    fit = eb.fit_talim(bal)
    assert fit["conv_flow"] == pytest.approx(30.0, rel=1e-2)
    assert fit["dT0"] == pytest.approx(4.8, abs=0.02)
    assert (fit["delay"], fit["tau"]) == (10, pytest.approx(30.0))


def test_fit_talim_skipped_without_talimout():
    bal = _fit_run().assign(TAlimout=np.nan)
    assert eb.fit_talim(bal) is None


def test_plots_write_files(tmp_path):
    df = _balance_input(ptot=[0.0, 25.0, 25.0], current=[0.0, 20e3, 20e3])
    bal = eb.energy_balance(df, WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)
    eb.plot(bal, tmp_path / "balance.png", "test")
    probes = {"H": "Flow1", "B": "Flow2"}
    eb.plot_raw(df, WIRING, probes, tmp_path / "raw.png", "test")
    assert (tmp_path / "balance.png").stat().st_size > 0
    assert (tmp_path / "raw.png").stat().st_size > 0


def test_parse_temp_offset():
    assert eb.parse_temp_offset("TSB=0.8") == ("tsb", 0.8)
    assert eb.parse_temp_offset("teb=-0.1") == ("teb", -0.1)
    for bad in ("tin=1", "tsb", "tsb=x"):
        with pytest.raises(argparse.ArgumentTypeError):
            eb.parse_temp_offset(bad)


def test_correct_temperatures_includes_supervision():
    df = pd.DataFrame({"teb": [15.0], "tsb": [25.8], "bdd_tsb": [25.9], "Tin1": [20.0]})
    out = eb.correct_temperatures(df, {"tsb": 0.8, "teb": 0.0})
    assert out.tsb.iloc[0] == pytest.approx(25.0)
    assert out.bdd_tsb.iloc[0] == pytest.approx(25.1)
    assert out.teb.iloc[0] == 15.0 and out.Tin1.iloc[0] == 20.0
    assert df.tsb.iloc[0] == 25.8  # input left untouched


def test_fit_hx_recovers_debitbrut_gain_and_offset():
    bal = _fit_run()
    deb = pd.Series(np.where(bal.P_magnet > 4, 1250.0, 1000.0), index=bal.index)
    p_ref = bal.P_magnet + bal.P_hyd + bal.P_alim.where(bal.Ptot_pupitre > 0, 0.0)
    drive = (1.1 * p_ref.interpolate() * 1e6 / (eb.RHO_CP * deb / 3600)).to_numpy()
    dt = eb._shift_filter(drive, 15, 40.0) + 0.8  # debitbrut reads 1.1 x true
    bal["Q_hx_cold"] = eb.RHO_CP * deb / 3600 * dt / 1e6
    fit = eb.fit_hx(bal, deb)
    assert fit["k"] == pytest.approx(1.1, rel=1e-3)
    assert fit["dT0"] == pytest.approx(0.8, abs=0.01)
    assert (fit["delay"], fit["tau"]) == (15, pytest.approx(40.0))


def test_talim_estimate_from_p_alim():
    df = _balance_input(ptot=[0.0, 0.0, 0.0], current=[0.0, 20e3, 20e3])
    df = df.assign(Ptot=(_loads(df) + 1.2).where(df.Courant_GR1 > 0, 0.0))
    bal = eb.energy_balance(
        df, WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0, talim_delay=0, talim_offset=2.0
    )
    tin = (df.Tin1 + df.Tin2) / 2
    rise = 1.2e6 / (eb.RHO_CP * 30e-3)  # P_alim 1.2 MW into 30 l/s
    expected = tin + 2.0 + np.array([0.0, rise, rise])  # P_alim 0 at rest
    assert bal.TAlim_est.to_numpy() == pytest.approx(expected.to_numpy())


def test_flow_dropouts_need_a_running_pump():
    df = pd.DataFrame(
        {
            "Flow1": [120.0, 0.0, 0.0, 120.0],
            "Rpm1": [2700.0, 2700.0, 0.0, 2700.0],
            "Flow2": [140.0, 140.0, 0.0, 3.0],
            "Rpm2": [2800.0, 2800.0, 0.0, 2800.0],
        }
    )
    # row 2: both pumps stopped (single-magnet run / rest), not a dropout
    assert eb.flow_dropouts(df).tolist() == [False, True, False, True]


def test_fits_ignore_flow_dropouts():
    bal = _fit_run()
    rho_q = eb.RHO_CP * bal.flow / 1e3
    rise = (0.89 * bal.P_magnet + bal.P_hyd) * 1e6 / rho_q
    bal["Tout"] = eb._shift_filter((bal.Tin + rise).to_numpy(), 22, 19.0)
    bal["Tout_est"] = bal.Tin + (bal.P_magnet + bal.P_hyd) * 1e6 / rho_q
    flow = bal.flow.copy()
    flow.iloc[3000:3600] = 120.0  # one meter reads 0 for 10 min
    keep = pd.Series(True, index=bal.index)
    keep.iloc[3000:3600] = False
    assert eb.fit_tout(bal, flow)["k"] != pytest.approx(0.89, rel=1e-2)
    fit = eb.fit_tout(bal, flow, keep)
    assert fit["k"] == pytest.approx(0.89, rel=1e-3)
    deb = pd.Series(1200.0, index=bal.index)
    p_ref = bal.P_magnet + bal.P_hyd + bal.P_alim.where(bal.Ptot_pupitre > 0, 0.0)
    drive = (1.1 * p_ref.interpolate() * 1e6 / (eb.RHO_CP * deb / 3600)).to_numpy()
    dt = eb._shift_filter(drive, 15, 40.0) + 0.8
    bal["Q_hx_cold"] = eb.RHO_CP * deb / 3600 * dt / 1e6
    bal.loc[~keep, "P_hyd"] = 0.2  # P_hyd uses the faulty flow
    assert eb.fit_hx(bal, deb, keep)["k"] == pytest.approx(1.1, rel=1e-3)


def _plateau_balance() -> pd.DataFrame:
    """Balance of a 12 min plateau at 20 kA per group."""
    df = _balance_input(ptot=[0.0] * 720, current=[20e3] * 720)
    df = df.assign(Ptot=_loads(df) + 1.2)
    return eb.energy_balance(df, WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)


def test_format_tables_power_split_and_heat_exchanger():
    bal = _plateau_balance()
    tables = eb.format_tables(eb.summarize(bal), bdd=False)
    power, hx = tables["power split [MW]"], tables["heat exchanger [MW]"]
    s = bal.iloc[-1]
    total = s.P_magnet + s.P_busbar_GR1 + s.P_busbar_GR2 + s.P_pump_el + s.P_conv
    row = power.iloc[0]
    assert row["Σ"] == pytest.approx(total, abs=1e-3)
    assert row["Ptot-Σ"] == pytest.approx(s.Ptot_pupitre - total, abs=1e-3)
    assert row["P_pump_el (P_hyd)"] == f"{s.P_pump_el:.3f} ({s.P_hyd:.3f})"
    assert row["P_alim (P_conv)"] == f"{s.P_alim:.3f} ({s.P_conv:.3f})"
    assert "P_pup" not in power
    p_in = s.P_magnet + s.P_hyd + s.P_alim
    assert hx.iloc[0]["P_in"] == pytest.approx(p_in, abs=1e-3)
    assert hx.iloc[0]["cold/in"] == pytest.approx(s.Q_hx_cold / p_in, abs=1e-3)
    assert "Q_hot_bdd" not in hx and "ted-Tout" not in hx
    assert (
        "Q_hot_bdd"
        in eb.format_tables(eb.summarize(bal), bdd=True)["heat exchanger [MW]"]
    )


def test_run_energy_same_layout():
    bal = _plateau_balance()
    energy = eb.run_energy(bal)
    assert energy.loc["run", "P_mag"] == pytest.approx(bal.P_magnet.sum() / 3600)
    assert energy.loc["run", "P_in"] == pytest.approx(
        (bal.P_magnet + bal.P_hyd + bal.P_alim).sum() / 3600
    )
    tables = eb.format_tables(energy, bdd=False)
    assert list(tables["power split [MW]"].index) == ["run"]


def test_repair_flows_fills_a_dropout_from_the_pump_head():
    n = 4000
    k = np.arange(n, dtype=float)
    rpm1 = np.clip(1000 + k, 1000, 2700)  # ramp then plateau
    rpm2 = np.clip(1000 + 1.2 * k, 1000, 2800)
    true1, true2 = 1.0 + 0.045 * rpm1, 0.5 + 0.050 * rpm2  # [l/s]
    bp = 4.0
    idx = T0 + pd.to_timedelta(k, unit="s")
    pup = pd.DataFrame(
        {
            "Flow1": true1,
            "Flow2": np.where((k >= 2500) & (k < 3100), 0.0, true2),  # dropout
            "Rpm1": rpm1,
            "Rpm2": rpm2,
            "HP1": bp + (true1 / 31.6) ** 2,
            "HP2": bp + (true2 / 33.0) ** 2,
            "BP": bp,
        },
        index=idx,
    )
    out, repaired = eb.repair_flows(pup)
    assert repaired["Flow1"] == {}
    assert repaired["Flow2"].get("dropout", 0) >= 590
    assert np.abs(out.Flow2 - true2).max() < 2.0
    assert out.Flow2_measured.iloc[2600] == 0.0
    assert "Flow1_measured" not in out


def test_q_hot_takes_the_talim_offset_out_of_the_supply_branch():
    df = _balance_input(ptot=[25.0, 25.0], current=[20e3, 20e3])
    args = (WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)
    plain = eb.energy_balance(df, *args)
    shifted = eb.energy_balance(df, *args, talim_offset=2.5)
    drop = eb.RHO_CP * 30e-3 * 2.5 / 1e6  # [MW]
    assert (plain.Q_hx_hot - shifted.Q_hx_hot).to_numpy() == pytest.approx([drop] * 2)


def test_implied_alim_flow_takes_the_talim_offset_out():
    df = _balance_input(ptot=[25.0], current=[20e3])
    args = (WIRING, 1.0, 1e-4, 0.023, 30.0, 0, 0, 0)
    bal = eb.energy_balance(df, *args, talim_offset=2.5)
    dt = df.TAlimout.iloc[0] - 2.5 - (df.Tin1.iloc[0] + df.Tin2.iloc[0]) / 2
    expected = 1e3 * bal.P_alim.iloc[0] * 1e6 / (eb.RHO_CP * dt)  # [l/s]
    assert bal.F_alim_implied.iloc[0] == pytest.approx(expected)
