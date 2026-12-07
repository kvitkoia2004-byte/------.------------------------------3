# Auto MPG: источник данных

- Название: Auto MPG, R. Quinlan (1993).
- Источник: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/9/auto+mpg
- Исходный CSV: https://archive.ics.uci.edu/static/public/9/data.csv
- DOI: https://doi.org/10.24432/C5859H
- Лицензия набора: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/
- Получен: 2026-11-29. CSV воспроизведён из текста, предоставленного источником, с разделителем запятой и переводами строк LF; строки и значения не отбирались и не исправлялись.
- В файле 398 записей. В `horsepower` шесть значений NaN; они оставлены в исходном виде. В `mpg` пропусков нет.

Пример запуска из директории `statistics_app`:

```sh
uv run --locked python -m statapp examples/auto_mpg.csv --column mpg --mean 23 --std 8 --alpha 0.05 --points 15 20 25 30
```

Параметры нормального распределения в примере выбраны для демонстрации. Сам по себе такой запуск не доказывает, что они были заданы независимо от данных. Для интерпретации p-value простых критериев параметры необходимо задать до анализа и независимо от исследуемой выборки.
