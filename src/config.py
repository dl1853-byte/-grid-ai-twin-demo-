"""Project-wide configuration for the Grid AI Twin demo."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StorageConfig:
    capacity_mwh: float = 260.0
    power_mw: float = 80.0
    initial_soc_mwh: float = 150.0
    min_soc_mwh: float = 35.0
    max_soc_mwh: float = 245.0
    eta_charge: float = 0.92
    eta_discharge: float = 0.9


@dataclass(frozen=True)
class DispatchConfig:
    hydro_max_mw: float = 210.0
    hydro_min_mw: float = 20.0
    hydro_daily_energy_mwh: float = 2850.0
    thermal_max_mw: float = 420.0
    thermal_min_mw: float = 40.0
    wind_max_mw: float = 180.0
    import_max_mw: float = 120.0
    carbon_ton_per_mwh_thermal: float = 0.82
    thermal_cost_yuan_mwh: float = 420.0
    hydro_cost_yuan_mwh: float = 72.0
    wind_cost_yuan_mwh: float = 38.0
    storage_cycle_cost_yuan_mwh: float = 18.0
    import_cost_yuan_mwh: float = 520.0
    curtailment_penalty_yuan_mwh: float = 160.0
    unserved_penalty_yuan_mwh: float = 12000.0
    carbon_cost_yuan_ton: float = 85.0


@dataclass(frozen=True)
class DemoConfig:
    storage: StorageConfig = StorageConfig()
    dispatch: DispatchConfig = DispatchConfig()
    timezone: str = "Asia/Shanghai"
