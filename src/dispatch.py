"""Dispatch optimizer for the virtual source-grid-load-storage demo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .config import DemoConfig


class DispatchError(RuntimeError):
    """Raised when dispatch optimization fails."""


def _var_index(t: int, name: str, n: int) -> int:
    order = {
        "hydro": 0,
        "thermal": 1,
        "import": 2,
        "charge": 3,
        "discharge": 4,
        "soc": 5,
        "curtail": 6,
        "unserved": 7,
    }
    return t * 8 + order[name]


def optimize_dispatch(load_df: pd.DataFrame, config: DemoConfig | None = None) -> pd.DataFrame:
    """Optimize hydro/wind/storage/thermal dispatch for one virtual day.

    The formulation is linear and intentionally small enough for a laptop demo.
    It respects hourly generation limits, storage SOC, a daily hydro energy budget,
    and a simplified energy-balance equation.
    """
    cfg = config or DemoConfig()
    dcfg = cfg.dispatch
    scfg = cfg.storage
    df = load_df.copy().reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise DispatchError("Empty input data.")

    num_vars = n * 8
    c = np.zeros(num_vars)
    bounds: list[tuple[float, float]] = []

    for t in range(n):
        # Objective: use low-carbon resources, penalize thermal, curtailment and unserved load.
        # Thermal/import marginal cost is higher during local peak hours, which makes
        # the optimizer charge storage in lower-stress hours and discharge at peaks.
        peak_index = float(df.loc[t, "local_peak_index"])
        price_multiplier = 0.35 + 0.85 * peak_index
        c[_var_index(t, "hydro", n)] = dcfg.hydro_cost_yuan_mwh
        c[_var_index(t, "thermal", n)] = price_multiplier * (
            dcfg.thermal_cost_yuan_mwh + dcfg.carbon_cost_yuan_ton * dcfg.carbon_ton_per_mwh_thermal
        )
        c[_var_index(t, "import", n)] = price_multiplier * dcfg.import_cost_yuan_mwh
        c[_var_index(t, "charge", n)] = dcfg.storage_cycle_cost_yuan_mwh
        c[_var_index(t, "discharge", n)] = dcfg.storage_cycle_cost_yuan_mwh
        c[_var_index(t, "soc", n)] = 0.01  # weak preference not to keep the battery full forever
        c[_var_index(t, "curtail", n)] = dcfg.curtailment_penalty_yuan_mwh
        c[_var_index(t, "unserved", n)] = dcfg.unserved_penalty_yuan_mwh

        bounds.extend(
            [
                (dcfg.hydro_min_mw, min(float(df.loc[t, "hydro_available_mw"]), dcfg.hydro_max_mw)),
                (dcfg.thermal_min_mw, dcfg.thermal_max_mw),
                (0, dcfg.import_max_mw),
                (0, scfg.power_mw),
                (0, scfg.power_mw),
                (scfg.min_soc_mwh, scfg.max_soc_mwh),
                (0, float(df.loc[t, "wind_available_mw"])),
                (0, 9999),
            ]
        )

    # Balance equation:
    # hydro + wind_available - curtail + thermal + import + discharge - charge + unserved = load
    A_eq = []
    b_eq = []
    for t in range(n):
        row = np.zeros(num_vars)
        row[_var_index(t, "hydro", n)] = 1
        row[_var_index(t, "thermal", n)] = 1
        row[_var_index(t, "import", n)] = 1
        row[_var_index(t, "discharge", n)] = 1
        row[_var_index(t, "charge", n)] = -1
        row[_var_index(t, "curtail", n)] = -1
        row[_var_index(t, "unserved", n)] = 1
        A_eq.append(row)
        b_eq.append(float(df.loc[t, "load_total_mw"] - df.loc[t, "wind_available_mw"]))

    # Storage SOC transition.
    for t in range(n):
        row = np.zeros(num_vars)
        row[_var_index(t, "soc", n)] = 1
        row[_var_index(t, "charge", n)] = -scfg.eta_charge
        row[_var_index(t, "discharge", n)] = 1 / scfg.eta_discharge
        if t > 0:
            row[_var_index(t - 1, "soc", n)] = -1
            rhs = 0.0
        else:
            rhs = scfg.initial_soc_mwh
        A_eq.append(row)
        b_eq.append(rhs)

    # Daily hydro energy budget.
    A_ub = []
    b_ub = []
    row = np.zeros(num_vars)
    for t in range(n):
        row[_var_index(t, "hydro", n)] = 1
    A_ub.append(row)
    b_ub.append(dcfg.hydro_daily_energy_mwh)

    # Prevent the one-day demo from unrealistically emptying the battery by the end.
    # This approximates an operational requirement to preserve next-day reserve.
    terminal_row = np.zeros(num_vars)
    terminal_row[_var_index(n - 1, "soc", n)] = -1
    A_ub.append(terminal_row)
    b_ub.append(-80.0)

    result = linprog(
        c,
        A_ub=np.array(A_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise DispatchError(f"Dispatch optimization failed: {result.message}")

    x = result.x
    x[np.abs(x) < 1e-8] = 0.0
    out = df.copy()
    for name in ["hydro", "thermal", "import", "charge", "discharge", "soc", "curtail", "unserved"]:
        out[f"{name}_mw" if name != "soc" else "storage_soc_mwh"] = [x[_var_index(t, name, n)] for t in range(n)]

    out["wind_used_mw"] = out["wind_available_mw"] - out["curtail_mw"]
    out["storage_net_mw"] = out["discharge_mw"] - out["charge_mw"]
    out["renewable_used_mw"] = out["hydro_mw"] + out["wind_used_mw"] + out["discharge_mw"]
    out["carbon_ton"] = out["thermal_mw"] * dcfg.carbon_ton_per_mwh_thermal
    out["thermal_cost_yuan"] = out["thermal_mw"] * dcfg.thermal_cost_yuan_mwh
    out["dispatch_cost_yuan"] = (
        out["hydro_mw"] * dcfg.hydro_cost_yuan_mwh
        + out["wind_used_mw"] * dcfg.wind_cost_yuan_mwh
        + out["thermal_mw"] * dcfg.thermal_cost_yuan_mwh
        + out["import_mw"] * dcfg.import_cost_yuan_mwh
        + (out["charge_mw"] + out["discharge_mw"]) * dcfg.storage_cycle_cost_yuan_mwh
        + out["curtail_mw"] * dcfg.curtailment_penalty_yuan_mwh
        + out["unserved_mw"] * dcfg.unserved_penalty_yuan_mwh
        + out["carbon_ton"] * dcfg.carbon_cost_yuan_ton
    )

    # Baseline: wind + fixed hydro profile + thermal/import, no storage optimization.
    fixed_hydro = np.minimum(out["hydro_available_mw"], dcfg.hydro_daily_energy_mwh / n)
    baseline_residual = out["load_total_mw"] - out["wind_available_mw"] - fixed_hydro
    baseline_thermal = np.clip(baseline_residual, dcfg.thermal_min_mw, dcfg.thermal_max_mw)
    baseline_import = np.clip(baseline_residual - baseline_thermal, 0, dcfg.import_max_mw)
    out["baseline_hydro_mw"] = fixed_hydro
    out["baseline_thermal_mw"] = baseline_thermal
    out["baseline_import_mw"] = baseline_import
    out["baseline_carbon_ton"] = baseline_thermal * dcfg.carbon_ton_per_mwh_thermal
    out["baseline_cost_yuan"] = (
        fixed_hydro * dcfg.hydro_cost_yuan_mwh
        + np.minimum(out["wind_available_mw"], out["load_total_mw"]) * dcfg.wind_cost_yuan_mwh
        + baseline_thermal * dcfg.thermal_cost_yuan_mwh
        + baseline_import * dcfg.import_cost_yuan_mwh
        + baseline_thermal * dcfg.carbon_ton_per_mwh_thermal * dcfg.carbon_cost_yuan_ton
    )

    numeric_cols = out.select_dtypes(include=["float64", "float32"]).columns
    out[numeric_cols] = out[numeric_cols].round(3)
    return out


def summarize_dispatch(dispatch_df: pd.DataFrame) -> dict[str, float]:
    """Return dashboard KPIs for the dispatch result."""
    total_load = float(dispatch_df["load_total_mw"].sum())
    thermal = float(dispatch_df["thermal_mw"].sum())
    baseline_thermal = float(dispatch_df["baseline_thermal_mw"].sum())
    carbon = float(dispatch_df["carbon_ton"].sum())
    baseline_carbon = float(dispatch_df["baseline_carbon_ton"].sum())
    cost = float(dispatch_df["dispatch_cost_yuan"].sum())
    baseline_cost = float(dispatch_df["baseline_cost_yuan"].sum())
    renewable = float(dispatch_df["hydro_mw"].sum() + dispatch_df["wind_used_mw"].sum())
    curtail = float(dispatch_df["curtail_mw"].sum())
    unserved = float(dispatch_df["unserved_mw"].sum())
    return {
        "total_load_mwh": total_load,
        "thermal_mwh": thermal,
        "thermal_reduction_mwh": baseline_thermal - thermal,
        "carbon_ton": carbon,
        "carbon_reduction_ton": baseline_carbon - carbon,
        "cost_yuan": cost,
        "cost_saving_yuan": baseline_cost - cost,
        "renewable_share_pct": 100 * renewable / total_load if total_load else 0,
        "curtailment_mwh": curtail,
        "unserved_mwh": unserved,
        "min_soc_mwh": float(dispatch_df["storage_soc_mwh"].min()),
        "max_soc_mwh": float(dispatch_df["storage_soc_mwh"].max()),
    }


def _format_time_windows(df: pd.DataFrame) -> str:
    """Format non-contiguous hourly rows as compact time windows."""
    if df.empty:
        return ""
    hours = sorted(pd.to_datetime(df["timestamp"]).dt.hour.tolist())
    ranges: list[tuple[int, int]] = []
    start = prev = hours[0]
    for hour in hours[1:]:
        if hour == prev + 1:
            prev = hour
        else:
            ranges.append((start, prev))
            start = prev = hour
    ranges.append((start, prev))
    parts = []
    for a, b in ranges:
        if a == b:
            parts.append(f"{a:02d}:00")
        else:
            parts.append(f"{a:02d}:00–{b:02d}:00")
    return "、".join(parts)


def build_dispatch_recommendations(dispatch_df: pd.DataFrame) -> list[str]:
    """Generate human-readable scheduling recommendations."""
    peak_row = dispatch_df.loc[dispatch_df["load_city_mw"].idxmax()]
    valley_row = dispatch_df.loc[dispatch_df["load_total_mw"].idxmin()]
    high_storage = dispatch_df[dispatch_df["discharge_mw"] > 5]
    charge_hours = dispatch_df[dispatch_df["charge_mw"] > 5]

    recs = [
        f"A区城市负荷峰值出现在 {pd.to_datetime(peak_row['timestamp']).strftime('%H:%M')}，建议优先使用水电 {peak_row['hydro_mw']:.0f}MW、储能放电 {peak_row['discharge_mw']:.0f}MW 支援。",
        f"全网低谷出现在 {pd.to_datetime(valley_row['timestamp']).strftime('%H:%M')}，建议火电压降至 {valley_row['thermal_mw']:.0f}MW，并保留工业园和数据中心刚性负荷供电。",
    ]
    if not high_storage.empty:
        recs.append(f"储能主要放电窗口为 {_format_time_windows(high_storage)}，用于削减局部高峰和降低火电爬坡压力。")
    if not charge_hours.empty:
        recs.append(f"储能主要充电窗口为 {_format_time_windows(charge_hours)}，优先吸收夜间风电和低谷富余电量。")
    if dispatch_df["unserved_mw"].sum() < 1e-6:
        recs.append("优化结果未出现缺供电量；生产环境仍需通过潮流、安全稳定和继电保护约束校验。")
    return recs
