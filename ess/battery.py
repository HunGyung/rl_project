"""배터리 1시간 충·방전. 전력 kW, 저장 에너지 kWh."""


def dispatch(request, load, energy, power, capacity, eta, cfg):
    """자가방전과 물리 한도를 적용한 뒤 충전, 방전, 종료 에너지를 반환한다."""
    lower = cfg["soc_min"] * capacity
    upper = cfg["soc_max"] * capacity
    energy = max(lower, energy * (1 - cfg["self_discharge_per_day"]) ** (1 / 24))
    charge = min(max(0, request), power, max(0, (upper - energy) / eta))
    discharge = min(max(0, -request), power, load, max(0, (energy - lower) * eta))
    return charge, discharge, energy + charge * eta - discharge / eta
