"""Обёртка над YOLO: пакетный инференс, фильтры классов и порогов (векторизованно)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .detections import Detections


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _resolve_classes(tokens: Optional[List[str]], names: Dict[int, str]) -> Optional[List[int]]:
    """Имена или номера классов -> список id."""
    if not tokens:
        return None
    by_name = {v.lower(): k for k, v in names.items()}
    ids = []
    for tok in tokens:
        if tok.isdigit() and int(tok) in names:
            ids.append(int(tok))
        elif tok.lower() in by_name:
            ids.append(by_name[tok.lower()])
        else:
            raise SystemExit(f"Неизвестный класс '{tok}'. Доступные: {names}")
    return ids


class Detector:
    def __init__(self, cfg: Config):
        if not cfg.model.is_file():
            raise SystemExit(f"Модель не найдена: {cfg.model}")
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("Установите зависимости: pip install -r requirements.txt")

        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        is_cuda = self.device not in ("cpu", "mps")
        self.half = cfg.half and is_cuda
        if cfg.half and not is_cuda:
            print("Предупреждение: --half работает только на CUDA-GPU, отключено.")

        self.model = YOLO(str(cfg.model))
        self.names: Dict[int, str] = dict(self.model.names)
        self.class_ids = _resolve_classes(cfg.classes, self.names)

        # Таблицы для векторного фильтра: порог и «разрешён ли» класс по id
        size = max(self.names) + 1
        by_name = {v.lower(): k for k, v in self.names.items()}
        self._thr = np.full(size, cfg.conf, np.float32)
        for name, value in cfg.class_conf.items():
            if name.lower() not in by_name:
                raise SystemExit(f"--class-conf: неизвестный класс '{name}'. Доступные: {self.names}")
            self._thr[by_name[name.lower()]] = value
        allowed = self.class_ids if self.class_ids is not None else list(self.names)
        self._allowed = np.zeros(size, bool)
        self._allowed[allowed] = True
        # модель запускаем с минимальным порогом, точный отбор — в _filter
        self.min_conf = float(self._thr[allowed].min())

        self._sahi_model = None
        if cfg.sahi:
            self._init_sahi()
        else:
            self._warmup()

        print(f"Модель: {cfg.model.name} | устройство: {self.device} | классы: {self.names}")

    # ---------- инициализация ----------
    def _init_sahi(self):
        try:
            from sahi import AutoDetectionModel
        except ImportError:
            raise SystemExit("Для --sahi нужен пакет: pip install sahi")
        dev = self.device
        sahi_dev = f"cuda:{dev}" if dev.isdigit() else dev
        self._sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=str(self.cfg.model),
            confidence_threshold=self.min_conf, device=sahi_dev,
        )

    def _warmup(self):
        """Прогрев: первая инференс-итерация (cudnn, выделение памяти) всегда медленнее."""
        dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), np.uint8)
        self._run_yolo([dummy])

    # ---------- инференс ----------
    def _run_yolo(self, frames):
        return self.model.predict(
            frames, conf=self.min_conf, iou=self.cfg.iou, imgsz=self.cfg.imgsz,
            device=self.device, half=self.half, classes=self.class_ids, verbose=False,
        )

    def _filter(self, xyxy: np.ndarray, conf: np.ndarray, cid: np.ndarray) -> Detections:
        if len(conf) == 0:
            return Detections.empty()
        mask = self._allowed[cid] & (conf >= self._thr[cid])
        if not mask.any():
            return Detections.empty()
        return Detections(np.rint(xyxy[mask]).astype(np.int32),
                          conf[mask].astype(np.float32), cid[mask])

    def predict(self, frames: List[np.ndarray]) -> List[Detections]:
        """Список BGR-кадров -> список Detections (весь список идёт одним батчем)."""
        if self._sahi_model is not None:
            return [self._predict_sahi(f) for f in frames]
        out = []
        for r in self._run_yolo(frames):
            b = r.boxes
            if b is None or len(b) == 0:
                out.append(Detections.empty())
                continue
            out.append(self._filter(
                b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                b.cls.cpu().numpy().astype(np.int32),
            ))
        return out

    def _predict_sahi(self, frame: np.ndarray) -> Detections:
        import cv2
        from sahi.predict import get_sliced_prediction
        res = get_sliced_prediction(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self._sahi_model,
            slice_height=self.cfg.tile, slice_width=self.cfg.tile,
            overlap_height_ratio=self.cfg.overlap, overlap_width_ratio=self.cfg.overlap,
            verbose=0,
        )
        preds = res.object_prediction_list
        if not preds:
            return Detections.empty()
        xyxy = np.array([[p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy] for p in preds], np.float32)
        conf = np.array([p.score.value for p in preds], np.float32)
        cid = np.array([p.category.id for p in preds], np.int32)
        return self._filter(xyxy, conf, cid)
