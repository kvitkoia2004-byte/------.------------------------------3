"""Независимый набор unittest: те же сценарии и данные, что и в pytest."""
import tempfile
import csv
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from statapp.csv_reader import read_column
from statapp.descriptive import modes, median, quantiles, empirical_cdf
from statapp.criteria import run_test
from statapp.cli import main

class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'data.csv'
        self.path.write_text('name,value\na,1\nb,2\nc,2\n', encoding='utf-8')

    def load_exam_grades(self):
        """Загрузить оценки, используемые в тестах статистических критериев."""
        data_path = Path(__file__).resolve().parents[2] / 'examples' / 'statistics_exam_grades.csv'
        with data_path.open(encoding='utf-8', newline='') as stream:
            return [float(row['exam2']) for row in csv.DictReader(stream)]

    def test_t01_csv_and_calculation(self):
        """Т01: выбранный столбец [1, 2, 2] читается из CSV и даёт медиану 2."""
        values = read_column(self.path, 'value')
        self.assertEqual(values, [1,2,2]); self.assertEqual(median(values), 2)

    def test_t02_mode_median(self):
        """Т02: проверить все моды и медиану для нечётной, чётной и одноэлементной выборок."""
        for data, expected_modes, expected_median in [([1,2,2,3,3],[2,3],2), ([4,1,2,3],[],2.5), ([7],[],7)]:
            with self.subTest(data=data):
                self.assertEqual(modes(data), expected_modes); self.assertEqual(median(data), expected_median)

    def test_t03_quantiles_ecdf(self):
        """Т03: проверить квантили, значения ЭФР и неизменность исходной выборки."""
        for data, q, expected, ecdf in [([1,2,3,4],0,1,[0,.5,1]), ([1,2,3,4],.25,1.75,[0,.5,1]), ([3,1],1,3,[0,.5,1])]:
            with self.subTest(data=data,q=q):
                original = data.copy()
                self.assertAlmostEqual(quantiles(data,[q])[0], expected, delta=1e-12)
                for actual, target in zip(empirical_cdf(data,[0,2,5]),ecdf): self.assertAlmostEqual(actual,target,delta=1e-12)
                self.assertEqual(data,original)

    def test_t04_t05_real(self):
        """Т04–Т05: проверить реальные статистики, p-value и решение обоих критериев, а также ошибку при σ = 0."""
        statistics_exam_grades = self.load_exam_grades()
        self.assertEqual(len(statistics_exam_grades), 233)
        for name, stat, p, reject in [('kolmogorov_smirnov', .08153193932138258, .08537441983466931, False), ('cramer_von_mises', .37646320106747566, .08336620993883703, False)]:
            with self.subTest(name=name):
                result = run_test(name, statistics_exam_grades, 72, 15, .05)
                self.assertAlmostEqual(result.statistic, stat, delta=1e-10)
                self.assertAlmostEqual(result.pvalue, p, delta=1e-8)
                self.assertEqual(result.reject, reject)
                with self.assertRaises(ValueError):
                    run_test(name, statistics_exam_grades, 72, 0, .05)

    def test_t06_translation_invariance(self):
        """Т06: сдвиг всех оценок и среднего на 10 сохраняет статистики и p-value обоих критериев."""
        shifted = [value + 10 for value in self.load_exam_grades()]
        for name, stat, p in [('kolmogorov_smirnov', .08153193932138258, .08537441983466931), ('cramer_von_mises', .37646320106747566, .08336620993883703)]:
            with self.subTest(name=name):
                result = run_test(name, shifted, 82, 15, .05)
                self.assertAlmostEqual(result.statistic, stat, delta=1e-10)
                self.assertAlmostEqual(result.pvalue, p, delta=1e-8)

    def test_mocked_external_result(self):
        """Подмена SciPy: при статистике 0,7 и p-value 0,01 гипотеза отклоняется при α = 0,05."""
        with patch('statapp.criteria.stats.kstest', return_value=SimpleNamespace(statistic=.7,pvalue=.01)):
            result=run_test('kolmogorov_smirnov',[1,2],0,1,.05)
            self.assertTrue(result.reject); self.assertEqual(result.statistic,.7)

    def test_csv_errors(self):
        """Проверить ошибки: нет файла, пустые данные, нет столбца, NaN и нечисловое значение."""
        with self.assertRaises(FileNotFoundError): read_column(self.path.parent / 'missing.csv','x')
        for content,column in [('x\n','x'),('x\n1\n','missing'),('x\nNaN\n','x'),('x\nno\n','x')]:
            with self.subTest(content=content,column=column):
                self.path.write_text(content,encoding='utf-8')
                with self.assertRaises(ValueError): read_column(self.path,column)

    def test_bad_parameters(self):
        """Проверить ошибки для неверного квантиля, пустой выборки и уровня значимости."""
        with self.assertRaises(ValueError): quantiles([1],[-.1])
        with self.assertRaises(ValueError): empirical_cdf([],[1])
        with self.assertRaises(ValueError): run_test('cramer_von_mises',[1,2],0,1,1)

    def test_cli_single_value(self):
        """При одном наблюдении вывести медиану и сообщение о недоступности критерия Крамера — Мизеса."""
        self.path.write_text('x\n1\n', encoding='utf-8')
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([str(self.path), '--column', 'x', '--mean', '0', '--std', '1', '--alpha', '.05', '--points', '0', '1'])
        self.assertEqual(status, 0)
        self.assertIn('недоступен', output.getvalue())
        self.assertIn('Медиана: 1', output.getvalue())

    def test_rejects_missing_or_extra_csv_fields(self):
        """Пустая строка и неверное число полей CSV вызывают ошибку с номером строки."""
        for content, line in [('x\n1\n\n2\n', 3), ('x,y\n1,2\n3\n', 3), ('x,y\n1,2\n3,4,5\n', 3)]:
            with self.subTest(content=content):
                self.path.write_text(content, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, f'Строка {line}'):
                    read_column(self.path, 'x')

    def test_csv_allows_newlines_in_quoted_fields(self):
        """Перенос строки внутри поля в кавычках допустим и не мешает чтению числового столбца."""
        self.path.write_text('label,x\n"one\ntwo",7\n', encoding='utf-8')
        self.assertEqual(read_column(self.path, 'x'), [7])

    def test_real_criteria_reject_different_reference(self):
        """Оба реальных критерия отклоняют гипотезу при μ = 70 и σ = 15 для 233 оценок."""
        statistics_exam_grades = self.load_exam_grades()
        for name, stat, p in [
            ('kolmogorov_smirnov', .13181659139573187, .0005443248686280433),
            ('cramer_von_mises', 1.3589765444738617, .00035292166822087356),
        ]:
            with self.subTest(name=name):
                result = run_test(name, statistics_exam_grades, 70, 15, .05)
                self.assertAlmostEqual(result.statistic, stat, delta=1e-10)
                self.assertAlmostEqual(result.pvalue, p, delta=1e-8)
                self.assertTrue(result.reject)
