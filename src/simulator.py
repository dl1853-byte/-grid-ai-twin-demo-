"""Virtual data generator for source-grid-load-storage demonstration.

The functions in this module deliberately avoid depending on real grid data.
They create plausible, repeatable 15-minute or hourly curves for a South China
hydro/wind/storage/thermal dispatch scenario.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY_PATH = ROOT / "data" / "topology.json"


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    city_peak_multiplier: float = 1.0
    industrial_multiplier: float = 1.0
    wind_multiplier: float = 1.0
    hydro_multiplier: float = 1.0
    fault_risk_multiplier: float = 1.0
    temperature_c: float = 30.0


SCENARIOS: dict[str, Scenario] = {
    "普通工作日": Scenario(
        name="普通工作日",
        description="居民、商业、工业负荷均处于常规水平。",
        temperature_c=30.0,
    ),
    "高温局部峰值": Scenario(
        name="高温局部峰值",
        description="A区空调和商业负荷显著上升，适合演示局部高峰支援调度。",
        city_peak_multiplier=1.23,
        industrial_multiplier=1.03,
        wind_multiplier=0.88,
        temperature_c=38.0,
    ),
    "夜间低谷强风": Scenario(
        name="夜间低谷强风",
        description="夜间居民商业负荷下降，但风电较高，适合演示储能充电和火电压降。",
        city_peak_multiplier=0.92,
        wind_multiplier=1.25,
        hydro_multiplier=0.92,
        temperature_c=25.0,
    ),
    "暴雨山火高风险": Scenario(
        name="暴雨山火高风险",
        description="输电通道风险升高，适合演示AI巡检、告警和检修工单。",
        city_peak_multiplier=1.06,
        industrial_multiplier=1.01,
        wind_multiplier=0.95,
        fault_risk_multiplier=1.45,
        temperature_c=34.0,
    ),
}


def load_topology(path: Path = TOPOLOGY_PATH) -> dict[str, Any]:
    """Load the small synthetic network topology."""
    return json.loads(path.read_text(encoding="utf-8"))


def _daily_shape(hours: np.ndarray, morning: float, afternoon: float, evening: float) -> np.ndarray:
    """Smooth daily load shape with three peaks."""
    return (
        morning * np.exp(-0.5 * ((hours - 8) / 2.0) ** 2)
        + afternoon * np.exp(-0.5 * ((hours - 14) / 3.0) ** 2)
        + evening * np.exp(-0.5 * ((hours - 20) / 2.4) ** 2)
    )


def generate_timeseries(
    scenario_name: str = "普通工作日",
    seed: int = 42,
    freq: str = "1h",
    periods: int = 24,
) -> pd.DataFrame:
    """Create virtual load, renewable and equipment telemetry.

    Parameters
    ----------
    scenario_name:
        One of ``SCENARIOS``.
    seed:
        Deterministic random seed.
    freq:
        Pandas frequency string. The demo uses hourly data by default.
    periods:
        Number of time steps.
    """
    scenario = SCENARIOS.get(scenario_name, SCENARIOS["普通工作日"])
    rng = np.random.default_rng(seed)

    index = pd.date_range("2026-05-25 00:00", periods=periods, freq=freq)
    hours = index.hour.to_numpy(dtype=float) + index.minute.to_numpy(dtype=float) / 60

    # City/commercial/residential load: strong afternoon and evening peaks.
    city = 118 + _daily_shape(hours, morning=42, afternoon=116, evening=82)
    city *= scenario.city_peak_multiplier
    city += rng.normal(0, 5.0, size=periods)

    # Industrial park and data center: mostly flat, 24-hour firm load.
    industrial = 142 * scenario.industrial_multiplier + 8 * np.sin(2 * np.pi * (hours - 5) / 24)
    industrial += rng.normal(0, 2.5, size=periods)
    data_center = 68 + 2.2 * np.sin(2 * np.pi * (hours + 2) / 24) + rng.normal(0, 1.0, periods)

    # Rural/mountain area: small load with evening peak.
    rural = 36 + _daily_shape(hours, morning=8, afternoon=12, evening=18) + rng.normal(0, 1.5, periods)

    # Wind tends to be higher at night and lower in afternoon for this synthetic day.
    wind_avail = 82 + 52 * np.cos(2 * np.pi * (hours - 2) / 24) + rng.normal(0, 8.0, periods)
    wind_avail = np.clip(wind_avail * scenario.wind_multiplier, 12, 180)

    # Hydro availability is smoother; higher water inflow in late afternoon in this simulation.
    hydro_avail = 142 + 34 * np.sin(2 * np.pi * (hours - 11) / 24) + rng.normal(0, 5.0, periods)
    hydro_avail = np.clip(hydro_avail * scenario.hydro_multiplier, 45, 225)

    # Temperature affects both risk and cooling demand.
    temperature = scenario.temperature_c + 2.5 * np.sin(2 * np.pi * (hours - 13) / 24) + rng.normal(0, 0.6, periods)

    total_load = city + industrial + data_center + rural
    local_peak_index = city / city.mean()

    df = pd.DataFrame(
        {
            "timestamp": index,
            "hour": hours,
            "load_city_mw": np.round(city, 2),
            "load_industrial_mw": np.round(industrial, 2),
            "load_datacenter_mw": np.round(data_center, 2),
            "load_rural_mw": np.round(rural, 2),
            "load_total_mw": np.round(total_load, 2),
            "wind_available_mw": np.round(wind_avail, 2),
            "hydro_available_mw": np.round(hydro_avail, 2),
            "temperature_c": np.round(temperature, 2),
            "local_peak_index": np.round(local_peak_index, 3),
            "scenario": scenario.name,
        }
    )

    # A simple nodal voltage / line loading estimate for visualization only.
    df["line_c_to_a_loading_pct"] = np.round(np.clip(38 + 0.08 * df["load_city_mw"] + rng.normal(0, 2, periods), 25, 98), 2)
    df["line_a_to_b_loading_pct"] = np.round(np.clip(42 + 0.11 * (df["load_industrial_mw"] + df["load_datacenter_mw"]) + rng.normal(0, 2, periods), 30, 104), 2)
    df["bus_a_voltage_pu"] = np.round(np.clip(1.025 - 0.00042 * (df["load_city_mw"] - df["load_city_mw"].mean()), 0.945, 1.045), 4)
    df["bus_b_voltage_pu"] = np.round(np.clip(1.018 - 0.00035 * (df["load_industrial_mw"] - df["load_industrial_mw"].mean()), 0.95, 1.04), 4)
    return df


def generate_fault_events(scenario_name: str = "普通工作日", seed: int = 7, count: int = 8) -> pd.DataFrame:
    """Create simulated AI inspection events."""
    scenario = SCENARIOS.get(scenario_name, SCENARIOS["普通工作日"])
    topology = load_topology()
    lines = topology["lines"]
    rng = np.random.default_rng(seed)

    defect_types = [
        ("绝缘子破损", 86),
        ("导线异物", 76),
        ("鸟巢隐患", 62),
        ("金具锈蚀", 58),
        ("杆塔倾斜", 84),
        ("树障接近", 72),
        ("山火烟雾", 94),
        ("配电房设备过热", 80),
    ]
    rows = []
    for i in range(count):
        line = lines[int(rng.integers(0, len(lines)))]
        defect, base = defect_types[int(rng.integers(0, len(defect_types)))]
        confidence = float(np.clip(rng.normal(0.86, 0.08), 0.55, 0.99))
        weather_factor = 1.0 + 0.012 * max(0, scenario.temperature_c - 30)
        risk = base * confidence * scenario.fault_risk_multiplier * weather_factor
        risk = float(np.clip(risk, 20, 99))
        severity = "低"
        if risk >= 82:
            severity = "高"
        elif risk >= 62:
            severity = "中"
        timestamp = pd.Timestamp("2026-05-25 08:00") + pd.Timedelta(minutes=int(rng.integers(0, 840)))
        rows.append(
            {
                "event_id": f"EVT-{seed:02d}-{i + 1:03d}",
                "timestamp": timestamp,
                "line_id": line["id"],
                "voltage_kv": line["voltage_kv"],
                "defect_type": defect,
                "confidence": round(confidence, 3),
                "risk_score": round(risk, 1),
                "severity": severity,
                "status": "待确认" if severity != "低" else "观察",
                "suggestion": make_repair_suggestion(defect, severity, line["voltage_kv"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["severity", "risk_score"], ascending=[True, False])


def make_repair_suggestion(defect_type: str, severity: str, voltage_kv: int | float) -> str:
    """Generate a deterministic maintenance recommendation."""
    if severity == "高":
        time_limit = "4小时内复核，24小时内处置"
    elif severity == "中":
        time_limit = "24小时内复核，72小时内处置"
    else:
        time_limit = "纳入下次计划巡视"

    if "山火" in defect_type:
        action = "联动山火监测与属地应急，核查线路保护区并准备临时降载或转供。"
    elif "绝缘子" in defect_type:
        action = "安排无人机复拍，检查同串绝缘子和金具，必要时开展带电更换。"
    elif "过热" in defect_type:
        action = "核查红外温升、负荷电流和接头压接状态，准备停电或旁路检修。"
    elif "树障" in defect_type:
        action = "复核安全距离，协调清障队伍并关注大风天气。"
    else:
        action = "派发运维工单，现场核实缺陷等级并上传复检图片。"

    return f"{voltage_kv}kV设备，建议{time_limit}。{action}"


def export_virtual_dataset(output_dir: Path, scenario_name: str = "普通工作日", seed: int = 42) -> None:
    """Export demo CSV files for offline inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_timeseries(scenario_name, seed).to_csv(output_dir / "virtual_timeseries.csv", index=False)
    generate_fault_events(scenario_name, seed).to_csv(output_dir / "virtual_fault_events.csv", index=False)
