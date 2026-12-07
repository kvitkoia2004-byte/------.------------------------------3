"""Консольный интерфейс приложения."""
import argparse
import csv
import math
import sys
from .csv_reader import read_column
from .descriptive import modes, median, quantiles, empirical_cdf
from .criteria import ENABLED_TESTS, NAMES, run_test

def main(argv: list[str] | None = None) -> int:
    """Обработать аргументы и вывести результаты; вернуть код завершения."""
    parser = argparse.ArgumentParser(description='Статистический анализ столбца CSV')
    parser.add_argument('path', help='путь к CSV в UTF-8')
    parser.add_argument('--column', required=True, help='имя числового столбца')
    parser.add_argument('--mean', type=float, required=True, help='математическое ожидание')
    parser.add_argument('--std', type=float, required=True, help='стандартное отклонение (> 0)')
    parser.add_argument('--alpha', type=float, required=True, help='уровень значимости (0 < alpha < 1)')
    parser.add_argument('--quantiles', type=float, nargs='+', default=[.25, .5, .75])
    parser.add_argument('--points', type=float, nargs='+', required=True)
    args = parser.parse_args(argv)
    try:
        values = read_column(args.path, args.column)
        qs = quantiles(values, args.quantiles)
        ecdf = empirical_cdf(values, args.points)
        if not math.isfinite(args.mean) or not math.isfinite(args.std) or args.std <= 0 or not math.isfinite(args.alpha) or not 0 < args.alpha < 1:
            raise ValueError('Требуются конечные μ и σ > 0 и уровень значимости 0 < α < 1')
        results = []
        for name in ENABLED_TESTS:
            if name == 'cramer_von_mises' and len(values) < 2:
                results.append((NAMES[name], None))
            else:
                results.append((NAMES.get(name, name), run_test(name, values, args.mean, args.std, args.alpha)))
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f'Ошибка: {exc}', file=sys.stderr)
        return 1
    print('\nСТАТИСТИЧЕСКИЙ АНАЛИЗ CSV')
    print('=' * 48)
    print('\nДАННЫЕ')
    print(f'  Файл: {args.path}')
    print(f'  Столбец: {args.column}')
    print(f'  Объём выборки: {len(values)}')

    print('\nОПИСАТЕЛЬНЫЕ СТАТИСТИКИ')
    found_modes = modes(values)
    print('  Мода: ' + (', '.join(f'{x:g}' for x in found_modes) if found_modes else 'отсутствует'))
    print(f'  Медиана: {median(values):g}')
    print('  Квантили:')
    for p, value in zip(args.quantiles, qs):
        print(f'    {p:g}  →  {value:g}')

    print('\nЭМПИРИЧЕСКАЯ ФУНКЦИЯ РАСПРЕДЕЛЕНИЯ')
    print('  Доля наблюдений, не превышающих указанную точку:')
    for point, value in zip(args.points, ecdf):
        print(f'    F({point:g}) = {value:g}  ({value:.2%})')

    print('\nПРОВЕРКА СООТВЕТСТВИЯ НОРМАЛЬНОМУ РАСПРЕДЕЛЕНИЮ')
    print(f'  Параметры: μ = {args.mean:g}, σ = {args.std:g}, α = {args.alpha:g}')
    for name, result in results:
        print(f'\n  {name}')
        if result is None:
            print('    Критерий недоступен: нужно минимум два наблюдения.')
        else:
            conclusion = 'гипотеза отклонена' if result.reject else 'нет оснований отклонить гипотезу'
            print(f'    Статистика: {result.statistic:.10g}')
            print(f'    p-value:    {result.pvalue:.10g}')
            print(f'    Вывод:      {conclusion}.')
    return 0
