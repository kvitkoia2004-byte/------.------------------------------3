"""Критерии согласия с нормальным распределением с заданными параметрами."""
from dataclasses import dataclass
from collections.abc import Sequence
import math
from scipy import stats
from .descriptive import _validated

ENABLED_TESTS = ['kolmogorov_smirnov', 'cramer_von_mises']
NAMES = {'kolmogorov_smirnov': 'Колмогоров — Смирнов', 'cramer_von_mises': 'Крамер — Мизес'}

@dataclass(frozen=True)
class TestResult:
    """Статистика критерия, p-value и решение."""
    name: str
    statistic: float
    pvalue: float
    reject: bool

def run_test(name: str, data: Sequence[float], mean: float, std: float, alpha: float) -> TestResult:
    """Проверить простую гипотезу о распределении N(mean, std²)."""
    values = _validated(data)
    if name not in NAMES:
        raise ValueError(f'Неизвестный критерий: {name}')
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Параметры распределения должны быть конечными, σ > 0')
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('Уровень значимости должен быть строго между 0 и 1')
    if name == 'cramer_von_mises' and len(values) < 2:
        raise ValueError('Для критерия Крамера — Мизеса нужны минимум два наблюдения')
    cdf = stats.norm(loc=mean, scale=std).cdf
    result = stats.kstest(values, cdf) if name == 'kolmogorov_smirnov' else stats.cramervonmises(values, cdf)
    return TestResult(NAMES[name], float(result.statistic), float(result.pvalue), bool(result.pvalue < alpha))
