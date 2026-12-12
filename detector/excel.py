"""Экспорт отчёта в Excel (results.xlsx): данные из detections.csv и диаграммы.

Отдельный запуск для уже готовых результатов:  python -m detector.excel output
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from .classes import ru

MAX_ROWS = 1_048_576
CHART_FILES = 30
FONT = Font(name="Arial")
BOLD = Font(name="Arial", bold=True)


def _row(ws, values, font=FONT):
    cells = []
    for value in values:
        cell = WriteOnlyCell(ws, value=value)
        cell.font = font
        if isinstance(value, str):
            cell.data_type = "s"  # имя файла, начинающееся с "=", не станет формулой
        cells.append(cell)
    ws.append(cells)


def _sheet(wb, title, header, widths):
    ws = wb.create_sheet(title)
    ws.freeze_panes = "A2"
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    _row(ws, header, BOLD)
    return ws


def _chart(title, horizontal=False):
    chart = BarChart()
    chart.type = "bar" if horizontal else "col"
    chart.title = title
    chart.title.overlay = False
    chart.roundedCorners = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    return chart


def _add_detections(wb, csv_path: Path) -> None:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        widths = [32, 9, 28, 9, 8, 8, 8, 8]
        ws, rows, part = _sheet(wb, "Детекции", header, widths), 1, 1
        for name, frame, label, conf, *box in reader:
            if rows == MAX_ROWS:  # длинное видео: продолжаем на следующем листе
                part += 1
                ws, rows = _sheet(wb, f"Детекции {part}", header, widths), 1
            _row(ws, [name, int(frame) if frame else None, ru(label), float(conf), *map(int, box)])
            rows += 1


def export(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    with open(out_dir / "summary.json", encoding="utf-8") as f:
        data = json.load(f)
    total = Counter(data["summary"]).most_common()
    classes = [name for name, _ in total]
    files = data["files"]

    wb = Workbook(write_only=True)

    ws = _sheet(wb, "Итоги", ["Класс", "Количество"], [32, 14])
    for name, count in total:
        _row(ws, [ru(name), count])
    if total:
        chart = _chart("Количество объектов по классам")
        chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=len(total) + 1),
                       titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(total) + 1))
        chart.legend = None
        chart.dataLabels = DataLabelList()
        chart.dataLabels.showVal = True
        for flag in ("showSerName", "showCatName", "showLegendKey", "showPercent"):
            setattr(chart.dataLabels, flag, False)
        chart.width, chart.height = 18, 9
        ws.add_chart(chart, "D2")

    ws = _sheet(wb, "По файлам", ["Файл", *map(ru, classes), "Всего"],
                [32] + [max(12, len(ru(c)) + 2) for c in classes] + [10])
    for name, counts in files.items():
        _row(ws, [name, *(counts.get(c, 0) for c in classes), sum(counts.values())])
    if classes and files:
        shown = min(len(files), CHART_FILES)
        title = "Объекты по файлам"
        if shown < len(files):
            title += f" (первые {shown} из {len(files)})"
        chart = _chart(title, horizontal=True)
        chart.add_data(Reference(ws, min_col=2, max_col=len(classes) + 1,
                                 min_row=1, max_row=shown + 1), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=shown + 1))
        chart.grouping, chart.overlap = "stacked", 100
        chart.x_axis.scaling.orientation = "maxMin"  # файлы сверху вниз, как в таблице
        chart.y_axis.crosses = "max"
        chart.legend.position = "b"
        chart.legend.overlay = False
        chart.width, chart.height = 22, max(9, shown * 0.6 + 4)
        ws.add_chart(chart, f"{get_column_letter(len(classes) + 4)}2")

    _add_detections(wb, out_dir / "detections.csv")

    path = out_dir / "results.xlsx"
    wb.save(path)
    return path


if __name__ == "__main__":
    print(export(Path(sys.argv[1] if len(sys.argv) > 1 else "output")))
