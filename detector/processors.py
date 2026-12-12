"""Обработка фото (батчи с предзагрузкой) и видео (потоки чтения/записи + батчи)."""
from __future__ import annotations

import itertools
import re
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from .io_utils import AsyncSaver, FrameReader, VideoSink, read_image

_video_ids = itertools.count(1)


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def process_images(items, detector, painter, report, cfg):
    """Пока GPU обрабатывает батч, соседний батч уже читается и декодируется в потоках."""
    if not items:
        return
    batches = list(_chunks(items, cfg.batch))
    saver = None if cfg.no_save else AsyncSaver(cfg.workers)
    out_root = cfg.out / "annotated"

    with ThreadPoolExecutor(cfg.workers) as pool:
        def submit(batch):
            return [(it, pool.submit(read_image, it.path)) for it in batch]

        nxt = submit(batches[0])
        try:
            for i in range(len(batches)):
                cur = nxt
                nxt = submit(batches[i + 1]) if i + 1 < len(batches) else None

                loaded = []
                for it, fut in cur:
                    img = fut.result()
                    if img is None:
                        print(f"[пропуск] не удалось прочитать изображение: {it.path}")
                        continue
                    loaded.append((it, img))
                if not loaded:
                    continue

                t0 = time.perf_counter()
                all_dets = detector.predict([img for _, img in loaded])
                per_img_ms = (time.perf_counter() - t0) / len(loaded) * 1000

                for (it, img), dets in zip(loaded, all_dets):
                    name = str(it.rel)
                    report.add(name, None, dets)
                    note = "" if len(dets) else " — ничего не найдено"
                    print(f"{name}: {len(dets)} объектов ({per_img_ms:.0f} мс){note}")
                    if saver or cfg.show:
                        out = painter.draw(img, dets)  # рисуем один раз для показа и сохранения
                        if cfg.show:
                            cv2.imshow("detect", out)
                            if cv2.waitKey(0) & 0xFF == ord("q"):
                                raise KeyboardInterrupt
                        if saver:
                            saver.submit(out_root / it.rel, out)
        finally:
            if saver:
                saver.close()


def process_video(source, label, detector, painter, report, cfg, is_cam=False):
    reader = FrameReader(source, is_cam)
    if not reader.opened:
        print(f"[пропуск] не удалось открыть: {source}")
        reader.close()
        return

    sink = None
    if not cfg.no_save:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "video"
        sink = VideoSink(cfg.out / "annotated" / f"{safe}_{next(_video_ids)}.mp4",
                         reader.fps, reader.size)

    show = cfg.show or is_cam
    batch_size = 1 if is_cam else cfg.batch   # у камеры важна минимальная задержка
    pending = []                               # (номер кадра, кадр, нужна ли детекция)
    state = {"last": None, "objects": 0, "need": 0, "stop": False}
    from .detections import Detections
    state["last"] = Detections.empty()

    def flush():
        todo = [f for _, f, nd in pending if nd]
        results = iter(detector.predict(todo)) if todo else iter(())
        for idx, frame, nd in pending:
            if nd:  # кадры, пропущенные через --skip, используют последние найденные рамки
                state["last"] = next(results)
                state["objects"] += len(state["last"])
                report.add(label, idx, state["last"])
            out = painter.draw(frame, state["last"])
            if sink:
                sink.write(out)
            if show:
                cv2.imshow("detect", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    state["stop"] = True
        pending.clear()
        state["need"] = 0

    t0 = time.perf_counter()
    idx = 0
    try:
        reader.start()
        for frame in reader:
            idx += 1
            need = (idx - 1) % cfg.skip == 0
            pending.append((idx, frame, need))
            state["need"] += need
            if is_cam or state["need"] >= batch_size:
                flush()
                if state["stop"]:
                    break
            if reader.total > 0 and idx % 200 == 0:
                print(f"  {label}: {idx}/{reader.total}")
        if pending and not state["stop"]:
            flush()
    finally:
        reader.close()
        if sink:
            sink.close()

    dt = max(time.perf_counter() - t0, 1e-9)
    print(f"{label}: кадров {idx}, детекций {state['objects']}, {idx / dt:.1f} кадр/с")
