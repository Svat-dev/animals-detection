"""Отчёты: потоковая запись CSV (без накопления в памяти), summary.json и Excel."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

from .detections import Detections

HEADER = ["file", "frame", "class", "conf", "x1", "y1", "x2", "y2"]


class Report:
    def __init__(self, out_dir: Path, names: Dict[int, str]):
        self.dir = out_dir
        self.names = names
        self.total: Counter = Counter()
        self.files: Dict[str, Counter] = {}
        self._f = open(out_dir / "detections.csv", "w", newline="", encoding="utf-8-sig")
        self._w = csv.writer(self._f)
        self._w.writerow(HEADER)

    def add(self, source: str, frame: Optional[int], det: Detections) -> None:
        counts = self.files.setdefault(source, Counter())
        if not len(det):
            return
        labels = [self.names[c] for c in det.cid.tolist()]
        counts.update(labels)
        self.total.update(labels)
        fr = "" if frame is None else frame
        self._w.writerows(
            (source, fr, name, round(conf, 4), x1, y1, x2, y2)
            for name, conf, (x1, y1, x2, y2)
            in zip(labels, det.conf.tolist(), det.xyxy.tolist())
        )

    def close(self) -> None:
        self._f.close()
        with open(self.dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump({"summary": dict(self.total),
                       "files": {k: dict(v) for k, v in self.files.items()}},
                      f, ensure_ascii=False, indent=2)
        self._export_excel()

    def _export_excel(self) -> None:
        try:
            from .excel import export
            export(self.dir)
        except ImportError:
            print("[внимание] Excel-отчёт не создан: установите openpyxl (pip install openpyxl)")
        except PermissionError:
            print("[внимание] Excel-отчёт не записан: закройте results.xlsx и повторите "
                  f'командой: python -m detector.excel "{self.dir}"')

    def __enter__(self) -> "Report":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
