#!/usr/bin/env python3
"""
Детекция объектов YOLO. Модель best.pt лежит рядом с этим файлом.

  python detect.py photo.jpg
  python detect.py photos/ --recursive --conf 0.4 --batch 16
  python detect.py photos/ --class-conf "person=0.6,car=0.3" --classes person car
  python detect.py big_photo.jpg --sahi --tile 640 --overlap 0.2
  python detect.py video.mp4 --show --skip 2
  python detect.py 0                      # веб-камера (выход: q)
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2

from detector.classes import ru
from detector.config import parse_args
from detector.drawing import Painter
from detector.io_utils import collect_files
from detector.model import Detector
from detector.processors import process_images, process_video
from detector.report import Report


def main(argv=None) -> None:
    cfg = parse_args(argv)
    is_cam = cfg.source.isdigit()

    items = []
    if not is_cam:
        src = Path(cfg.source)
        if not src.exists():
            raise SystemExit(f"Путь не найден: {src}")
        items = collect_files(src, cfg.recursive)
        if not items:
            raise SystemExit("Подходящих фото/видео не найдено")

    detector = Detector(cfg)
    painter = Painter(detector.names)
    cfg.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with Report(cfg.out, detector.names) as report:
        try:
            if is_cam:
                process_video(cfg.source, f"camera_{cfg.source}", detector, painter, report, cfg, is_cam=True)
            else:
                process_images([i for i in items if not i.is_video], detector, painter, report, cfg)
                for it in (i for i in items if i.is_video):
                    process_video(it.path, str(it.rel), detector, painter, report, cfg)
        except KeyboardInterrupt:
            print("\nОстановлено пользователем.")
        finally:
            cv2.destroyAllWindows()
        total = dict(report.total)

    print("\nИтого по классам:", {ru(k): v for k, v in total.items()} or "ничего не найдено")
    print(f"Время: {time.perf_counter() - t0:.1f} с | результаты: {cfg.out.resolve()}")


if __name__ == "__main__":
    main()
