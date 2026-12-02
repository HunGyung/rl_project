"""공장 시간별 부하 CSV 읽기."""
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path


def load_year(path, year):
    """확인된 데이터 정의: load_01=00~01시 kWh. 요청한 연도만 검사하고 사용한다."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = datetime.strptime(row["date"], "%Y-%m-%d")
            if day.year != year:
                continue
            for hour in range(24):
                value = float(row[f"load_{hour + 1:02d}"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid load: {day}, hour={hour}")
                rows.append((day + timedelta(hours=hour), value))
    start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    if len(rows) != int((end - start).total_seconds() / 3600):
        raise ValueError(f"Incomplete year: {year}")
    for i, (date, _) in enumerate(rows):
        if date != start + timedelta(hours=i):
            raise ValueError(f"Duplicate, unordered or missing timestamp: {date}")
    return {month: [(d, x) for d, x in rows if d.month == month]
            for month in range(1, 13)}
