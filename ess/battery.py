"""배터리 1시간 충·방전. 전력 kW, 저장 에너지 kWh."""


def energy_after_self_discharge(energy, capacity, cfg):
    """한 시간 자가방전 뒤의 저장 에너지 (SoC 하한 아래로는 내려가지 않는다)."""
    return max(cfg["soc_min"] * capacity, energy * (1 - cfg["self_discharge_per_day"]) ** (1 / 24))


def dispatch(request, load, energy, power, capacity, eta, cfg, *, discharge_floor=None):
    """자가방전과 물리 한도를 적용한 뒤 충전, 방전, 종료 에너지를 반환한다.

    discharge_floor: 방전만 이 저장 에너지(kWh) 아래로 내려가지 않게 한다 (예비량 실험, 2026-12-03).
                     None이면 SoC 하한까지 방전할 수 있다(기본, 이전과 같은 계산)."""
    lower = cfg["soc_min"] * capacity
    upper = cfg["soc_max"] * capacity
    energy = energy_after_self_discharge(energy, capacity, cfg)
    floor = lower if discharge_floor is None else max(lower, discharge_floor)
    charge = min(max(0, request), power, max(0, (upper - energy) / eta))
    discharge = min(max(0, -request), power, load, max(0, (energy - floor) * eta))
    return charge, discharge, energy + charge * eta - discharge / eta
