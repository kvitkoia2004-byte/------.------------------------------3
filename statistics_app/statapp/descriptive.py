"""Описательные статистики и эмпирическая функция распределения."""
from collections import Counter
from collections.abc import Sequence
import math
import statistics

def _validated(data: Sequence[float]) -> list[float]:
    values = list(data)
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('Выборка должна содержать конечные числа')
    return values

def modes(data: Sequence[float]) -> list[float]:
    """Вернуть все наиболее частые значения; без повторов — пустой список."""
    counts = Counter(_validated(data))
    highest = max(counts.values())
    return sorted(x for x, count in counts.items() if count == highest) if highest > 1 else []

def median(data: Sequence[float]) -> float:
    """Вернуть медиану, не изменяя выборку."""
    return float(statistics.median(_validated(data)))

def quantiles(data: Sequence[float], probabilities: Sequence[float]) -> list[float]:
    """Вычислить квантили линейной интерполяцией по позиции (n-1)p."""
    values = sorted(_validated(data))
    result = []
    for p in probabilities:
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Уровень квантиля должен быть конечным числом от 0 до 1')
        position = (len(values) - 1) * p
        left, right = math.floor(position), math.ceil(position)
        result.append(values[left] + (values[right] - values[left]) * (position - left))
    return result

def empirical_cdf(data: Sequence[float], points: Sequence[float]) -> list[float]:
    """Вернуть доли наблюдений, не превосходящих заданные точки."""
    values = _validated(data)
    if not all(math.isfinite(point) for point in points):
        raise ValueError('Точки должны быть конечными числами')
    return [sum(value <= point for value in values) / len(values) for point in points]
