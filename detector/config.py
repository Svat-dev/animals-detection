from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

IMG_EXT = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VID_EXT = frozenset({".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"})
ROOT = Path(__file__).resolve().parent.parent  # папка с detect.py и best.pt


@dataclass(frozen=True)
class Config:
    source: str
    model: Path
    conf: float
    class_conf: Dict[str, float]
    classes: Optional[List[str]]
    iou: float
    imgsz: int
    device: Optional[str]
    half: bool
    sahi: bool
    tile: int
    overlap: float
    batch: int
    workers: int
    recursive: bool
    skip: int
    show: bool
    no_save: bool
    out: Path


def _parse_class_conf(raw: Optional[str], parser: argparse.ArgumentParser) -> Dict[str, float]:
    result: Dict[str, float] = {}
    if not raw:
        return result
    for part in raw.split(","):
        key, sep, val = part.partition("=")
        try:
            if not sep:
                raise ValueError
            result[key.strip()] = float(val)
        except ValueError:
            parser.error(f"--class-conf: неверный фрагмент '{part}' (нужно имя=число)")
    return result


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(
        description="YOLO: детекция на фото, папках, видео и веб-камере",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", help="фото, папка, видео или номер камеры (например, 0)")
    p.add_argument("--model", type=Path, default=ROOT / "best.pt", help="путь к модели")
    p.add_argument("--conf", type=float, default=0.25, help="общий порог уверенности")
    p.add_argument("--class-conf", help='пороги по классам: "person=0.6,car=0.3"')
    p.add_argument("--classes", nargs="+", help="оставить только эти классы (имена или номера)")
    p.add_argument("--iou", type=float, default=0.5, help="порог NMS (меньше = меньше дублей)")
    p.add_argument("--imgsz", type=int, default=640, help="размер входа сети")
    p.add_argument("--device", help="0, 1, cpu, mps (по умолчанию автоопределение)")
    p.add_argument("--half", action="store_true", help="FP16 (только GPU)")
    p.add_argument("--sahi", action="store_true", help="нарезка на тайлы для мелких объектов")
    p.add_argument("--tile", type=int, default=640, help="размер тайла для --sahi")
    p.add_argument("--overlap", type=float, default=0.2, help="перекрытие тайлов для --sahi")
    p.add_argument("--batch", type=int, default=8, help="размер батча (фото и видеофайлы)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4),
                   help="потоков для чтения/записи файлов")
    p.add_argument("--recursive", action="store_true", help="искать файлы в подпапках")
    p.add_argument("--skip", type=int, default=1, help="для видео: детектировать каждый N-й кадр")
    p.add_argument("--show", action="store_true", help="показывать результат в окне (q — выход)")
    p.add_argument("--no-save", action="store_true", help="не сохранять картинки/видео")
    p.add_argument("--out", type=Path, default=Path("output"), help="папка результатов")
    a = p.parse_args(argv)

    for name in ("conf", "iou", "overlap"):
        if not 0.0 <= getattr(a, name) <= 1.0:
            p.error(f"--{name} должен быть в диапазоне 0..1")
    for name in ("imgsz", "tile", "batch", "workers", "skip"):
        if getattr(a, name) < 1:
            p.error(f"--{name} должен быть >= 1")

    return Config(
        source=a.source, model=a.model, conf=a.conf,
        class_conf=_parse_class_conf(a.class_conf, p), classes=a.classes,
        iou=a.iou, imgsz=a.imgsz, device=a.device, half=a.half,
        sahi=a.sahi, tile=a.tile, overlap=a.overlap, batch=a.batch,
        workers=a.workers, recursive=a.recursive, skip=a.skip,
        show=a.show, no_save=a.no_save, out=a.out,
    )
