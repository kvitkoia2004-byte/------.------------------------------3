"""Независимая имитационная проверка p-value для данных OpenIntro.

Моделируются независимые равномерные выборки: при верной непрерывной
гипотезе значения функции распределения имеют равномерный закон.
"""
import csv
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'examples' / 'statistics_exam_grades.csv'
REPETITIONS = 200_000
SEED = 20261129
BATCH = 2_000


def main() -> None:
    """Показать статистики и оценки хвостовых вероятностей методом Монте-Карло."""
    with DATA.open(encoding='utf-8', newline='') as stream:
        observations = sorted(float(row['exam2']) for row in csv.DictReader(stream))
    n = len(observations)
    cumulative = [(1 + math.erf((x - 72) / (15 * math.sqrt(2)))) / 2 for x in observations]
    observed_d = max(max((i + 1) / n - f, f - i / n) for i, f in enumerate(cumulative))
    observed_w = 1 / (12 * n) + sum((f - (2 * i + 1) / (2 * n)) ** 2 for i, f in enumerate(cumulative))
    rng = np.random.default_rng(SEED)
    i = np.arange(1, n + 1)
    ks_hits = cvm_hits = 0
    for start in range(0, REPETITIONS, BATCH):
        samples = np.sort(rng.random((min(BATCH, REPETITIONS - start), n)), axis=1)
        d = np.maximum((i / n - samples).max(axis=1), (samples - (i - 1) / n).max(axis=1))
        w = 1 / (12 * n) + ((samples - (2 * i - 1) / (2 * n)) ** 2).sum(axis=1)
        ks_hits += int(np.count_nonzero(d >= observed_d))
        cvm_hits += int(np.count_nonzero(w >= observed_w))
    print(f'Выборка: {n}; симуляций: {REPETITIONS}; seed: {SEED}')
    for name, stat, count in [('Колмогоров — Смирнов', observed_d, ks_hits), ('Крамер — Мизес', observed_w, cvm_hits)]:
        p = count / REPETITIONS
        se = math.sqrt(p * (1 - p) / REPETITIONS)
        print(f'{name}: статистика={stat:.12g}; p≈{p:.6f}; стандартная ошибка≈{se:.6f}; превышений={count}')


if __name__ == '__main__':
    main()
