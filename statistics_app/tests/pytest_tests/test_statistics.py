"""Сценарии Т01–Т06 для pytest; ожидаемые данные заданы явно."""
from types import SimpleNamespace
from pathlib import Path
import csv
import pytest
from statapp.csv_reader import read_column
from statapp.descriptive import modes, median, quantiles, empirical_cdf
from statapp.criteria import run_test
from statapp.cli import main

@pytest.fixture
def statistics_exam_grades():
    path = Path(__file__).resolve().parents[2] / 'examples' / 'statistics_exam_grades.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        return [float(row['exam2']) for row in csv.DictReader(stream)]

@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / 'data.csv'
    path.write_text('name,value\na,1\nb,2\nc,2\n', encoding='utf-8')
    return path

def test_t01_csv_and_calculation(csv_file):
    """Т01: выбранный столбец [1, 2, 2] читается из CSV и даёт медиану 2."""
    values = read_column(csv_file, 'value')
    assert values == [1, 2, 2]
    assert median(values) == 2

@pytest.mark.parametrize('data,expected_modes,expected_median', [
    ([1, 2, 2, 3, 3], [2, 3], 2), ([4, 1, 2, 3], [], 2.5), ([7], [], 7),
])
def test_t02_mode_median(data, expected_modes, expected_median):
    """Т02: проверить все моды и медиану для нечётной, чётной и одноэлементной выборок."""
    assert modes(data) == expected_modes
    assert median(data) == expected_median

@pytest.mark.parametrize('data,q,expected,ecdf', [([1,2,3,4], 0, 1, [0,.5,1]), ([1,2,3,4], .25, 1.75, [0,.5,1]), ([3,1], 1, 3, [0,.5,1])])
def test_t03_quantiles_and_ecdf(data, q, expected, ecdf):
    """Т03: проверить квантили, значения ЭФР и неизменность исходной выборки."""
    original = data.copy()
    assert quantiles(data, [q])[0] == pytest.approx(expected, abs=1e-12)
    assert empirical_cdf(data, [0, 2, 5]) == pytest.approx(ecdf, abs=1e-12)
    assert data == original

@pytest.mark.parametrize('name,stat,p,reject', [
    ('kolmogorov_smirnov', .08153193932138258, .08537441983466931, False),
    ('cramer_von_mises', .37646320106747566, .08336620993883703, False),
])
def test_t04_t05_real(name, stat, p, reject, statistics_exam_grades):
    """Т04–Т05: проверить реальные статистики, p-value и решение обоих критериев, а также ошибку при σ = 0."""
    assert len(statistics_exam_grades) == 233
    result = run_test(name, statistics_exam_grades, 72, 15, .05)
    assert result.statistic == pytest.approx(stat, abs=1e-10)
    assert result.pvalue == pytest.approx(p, abs=1e-8)
    assert result.reject is reject
    with pytest.raises(ValueError):
        run_test(name, statistics_exam_grades, 72, 0, .05)

def test_t06_translation_invariance(statistics_exam_grades):
    """Т06: сдвиг всех оценок и среднего на 10 сохраняет статистики и p-value обоих критериев."""
    shifted = [value + 10 for value in statistics_exam_grades]
    for name, stat, p in [
        ('kolmogorov_smirnov', .08153193932138258, .08537441983466931),
        ('cramer_von_mises', .37646320106747566, .08336620993883703),
    ]:
        result = run_test(name, shifted, 82, 15, .05)
        assert result.statistic == pytest.approx(stat, abs=1e-10)
        assert result.pvalue == pytest.approx(p, abs=1e-8)

def test_mocked_external_result(monkeypatch):
    """Подмена SciPy: при статистике 0,7 и p-value 0,01 гипотеза отклоняется при α = 0,05."""
    monkeypatch.setattr('statapp.criteria.stats.kstest', lambda *a, **k: SimpleNamespace(statistic=.7, pvalue=.01))
    result = run_test('kolmogorov_smirnov', [1,2], 0, 1, .05)
    assert result.reject and result.statistic == .7

def test_csv_errors(tmp_path):
    """Проверить ошибки: нет файла, пустые данные, нет столбца, NaN и нечисловое значение."""
    with pytest.raises(FileNotFoundError): read_column(tmp_path / 'missing.csv', 'x')
    path = tmp_path / 'bad.csv'
    for content, column in [('x\n', 'x'), ('x\n1\n', 'missing'), ('x\nNaN\n', 'x'), ('x\nno\n', 'x')]:
        path.write_text(content, encoding='utf-8')
        with pytest.raises(ValueError): read_column(path, column)

def test_bad_parameters():
    """Проверить ошибки для неверного квантиля, пустой выборки и уровня значимости."""
    with pytest.raises(ValueError): quantiles([1], [-.1])
    with pytest.raises(ValueError): empirical_cdf([], [1])
    with pytest.raises(ValueError): run_test('cramer_von_mises', [1,2], 0, 1, 1)

def test_cli_single_value(tmp_path, capsys):
    """При одном наблюдении вывести медиану и сообщение о недоступности критерия Крамера — Мизеса."""
    path = tmp_path / 'one.csv'; path.write_text('x\n1\n', encoding='utf-8')
    assert main([str(path), '--column', 'x', '--mean', '0', '--std', '1', '--alpha', '.05', '--points', '0', '1']) == 0
    out = capsys.readouterr().out
    assert 'недоступен' in out and 'Медиана: 1' in out

@pytest.mark.parametrize('content,line', [('x\n1\n\n2\n', 3), ('x,y\n1,2\n3\n', 3), ('x,y\n1,2\n3,4,5\n', 3)])
def test_rejects_missing_or_extra_csv_fields(tmp_path, content, line):
    """Пустая строка и неверное число полей CSV вызывают ошибку с номером строки."""
    path = tmp_path / 'invalid.csv'
    path.write_text(content, encoding='utf-8')
    with pytest.raises(ValueError, match=f'Строка {line}'):
        read_column(path, 'x')

def test_csv_allows_newlines_in_quoted_fields(tmp_path):
    """Перенос строки внутри поля в кавычках допустим и не мешает чтению числового столбца."""
    path = tmp_path / 'multiline.csv'
    path.write_text('label,x\n"one\ntwo",7\n', encoding='utf-8')
    assert read_column(path, 'x') == [7]

@pytest.mark.parametrize('name,stat,p', [
    ('kolmogorov_smirnov', .13181659139573187, .0005443248686280433),
    ('cramer_von_mises', 1.3589765444738617, .00035292166822087356),
])
def test_real_criteria_reject_different_reference(name, stat, p, statistics_exam_grades):
    """Оба реальных критерия отклоняют гипотезу при μ = 70 и σ = 15 для 233 оценок."""
    result = run_test(name, statistics_exam_grades, 70, 15, .05)
    assert result.statistic == pytest.approx(stat, abs=1e-10)
    assert result.pvalue == pytest.approx(p, abs=1e-8)
    assert result.reject
