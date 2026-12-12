from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) int32: x1, y1, x2, y2
    conf: np.ndarray  # (N,)  float32
    cid: np.ndarray   # (N,)  int32: номер класса

    def __len__(self) -> int:
        return len(self.conf)

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.int32), np.zeros(0, np.float32), np.zeros(0, np.int32))
