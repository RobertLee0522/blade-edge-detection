"""
SAM2 分割後端 (Ultralytics runtime) —— 給沒有 CUDA GPU、也連不到官方權重站的環境用。

為什麼需要這個 (而不是直接用 sam2_segment.py):
  sam2_segment.py 走的是 Meta 官方 `sam2` 套件 + `sam2.1_hiera_*.pt` 權重，
  權重只放在 dl.fbaipublicfiles.com 與 huggingface.co。在受限網路環境 (例如
  雲端沙箱) 這兩個網域可能被擋掉，官方權重就抓不到。Ultralytics 把**同一份
  Meta SAM 2.1 權重**重新封裝後放在 GitHub release，那條路通得過，
  而且 CPU 也能跑 (large 模型約 40 秒/張)。

模型/權重是同一個 SAM 2.1 hiera-large，只是 runtime 換成 ultralytics。
分割出來的遮罩一樣交給 main.py 的幾何流程做對齊與缺陷判定。

用法:
    seg = Sam2UltralyticsSegmenter()
    result = seg.segment_from_click("photo.jpg", 1000, 1600)   # 回傳 PreprocessResult
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import cv2
import numpy as np

from main import PreprocessResult
from sam2_segment import load_image_bgr

DEFAULT_CHECKPOINT = "checkpoints/sam2.1_l.pt"
# Ultralytics 釋出的 SAM 2.1 權重 (與 Meta 官方同一份參數，只是封裝格式不同)
CHECKPOINT_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_l.pt"


class Sam2UltralyticsSegmenter:
    """點擊式 SAM2 分割。模型只載入一次，可重複對多張影像使用。"""

    def __init__(self, checkpoint: str = None):
        self.checkpoint = checkpoint or os.environ.get("SAM2_CHECKPOINT", DEFAULT_CHECKPOINT)
        self._model = None

    def load_model(self):
        if self._model is None:
            if not os.path.exists(self.checkpoint):
                raise FileNotFoundError(
                    f"找不到 SAM2 權重: {self.checkpoint}\n"
                    f"請下載: curl -L {CHECKPOINT_URL} -o {self.checkpoint}"
                )
            from ultralytics import SAM
            self._model = SAM(self.checkpoint)
        return self._model

    def segment(self, image_bgr: np.ndarray, points: Sequence[Sequence[float]],
                labels: Sequence[int], work_scale: float = 1.0) -> PreprocessResult:
        """
        points/labels: SAM2 提示點與標籤 (1=前景, 0=背景/排除)，座標在原圖尺度上。

        work_scale: 分割一律在**原圖解析度**下做 (遮罩邊界最準)，之後才把影像與
                    遮罩一起縮到 work_scale 交給幾何流程。這樣可以兼顧
                    「分割精度」與「ICP 對齊速度」，且所有量測都在同一座標系。
        """
        model = self.load_model()
        # 注意: points 必須包成 [[p1, p2, ...]] (多一層巢狀)。ultralytics 把
        # shape (N,2) 解讀成「N 個各自獨立的物體」，這樣負向點 (label=0) 會被當成
        # 另一個物體而完全失效; 包成 (1,N,2) 才是「同一個物體的 N 個提示點」。
        result = model(image_bgr, points=[[list(map(float, p)) for p in points]],
                       labels=[list(labels)], verbose=False)[0]
        if result.masks is None or len(result.masks.data) == 0:
            raise RuntimeError("SAM2 沒有回傳任何遮罩，請換一個點擊位置")

        mask = (result.masks.data[0].cpu().numpy() * 255).astype(np.uint8)
        return self._to_result(image_bgr, mask, work_scale)

    def segment_from_click(self, image_path: str, x: float, y: float,
                           exclude_points: Optional[Sequence[Sequence[float]]] = None,
                           work_scale: float = 1.0) -> PreprocessResult:
        image = load_image_bgr(image_path)
        pts = [[x, y]]
        labels = [1]
        for p in (exclude_points or []):
            pts.append(list(p))
            labels.append(0)
        return self.segment(image, pts, labels, work_scale=work_scale)

    @staticmethod
    def _to_result(image_bgr: np.ndarray, mask: np.ndarray,
                   work_scale: float) -> PreprocessResult:
        image = image_bgr
        if work_scale != 1.0:
            image = cv2.resize(image, None, fx=work_scale, fy=work_scale,
                               interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                              interpolation=cv2.INTER_AREA)
            mask = ((mask > 127) * 255).astype(np.uint8)

        # 只保留最大連通元件，去掉 SAM2 偶爾附帶的零星小塊
        n_labels, labels_img, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n_labels <= 1:
            raise RuntimeError("SAM2 遮罩是空的")
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = ((labels_img == largest) * 255).astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)

        return PreprocessResult(
            image=image, gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask=mask,
            contour=contour.reshape(-1, 2).astype(np.float64), contour_raw=contour,
        )
