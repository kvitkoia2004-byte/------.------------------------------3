"""Чтение выбранного числового столбца CSV."""
import csv
import math
from pathlib import Path


def read_column(path: str | Path, column: str) -> list[float]:
    """Прочитать столбец CSV, указывая положение ошибочных значений."""
    values: list[float] = []
    with open(path, encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if not header or column not in header:
            raise ValueError(f'Столбец {column!r} отсутствует в заголовке')
        if header.count(column) != 1:
            raise ValueError(f'Столбец {column!r} указан несколько раз')
        index = header.index(column)
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f'Строка {reader.line_num}: ожидается {len(header)} полей, получено {len(row)}'
                )
            raw = row[index]
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f'Строка {reader.line_num}, столбец {column!r}: нечисловое значение {raw!r}') from exc
            if not math.isfinite(value):
                raise ValueError(f'Строка {reader.line_num}, столбец {column!r}: требуется конечное число')
            values.append(value)
    if not values:
        raise ValueError('В выбранном столбце нет данных')
    return values
