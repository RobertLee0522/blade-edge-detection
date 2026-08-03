"""
陶瓷片彩色分割 (不需要 GPU/SAM2) —— 專供「米白陶瓷片 + 金屬治具 + 白牆」這類照片。

為什麼需要它: main.py 模組1 的灰階閾值分割只看亮度，而照片裡陶瓷片、白牆、
金屬治具的亮度非常接近，切不開；SAM2 則需要 GPU 與 898MB 權重。實際觀察發現
陶瓷片是「暖色 (偏黃)」，白牆與金屬治具都是中性甚至偏冷色，因此改用 LAB 色彩
空間的 b* 通道 (藍<->黃) 就能穩定地把陶瓷片單獨切出來。

切出遮罩之後就交回 main.py 既有的幾何流程 (對齊/缺陷偵測/損耗%)，
缺陷判定依然只看輪廓幾何，不看顏色。
"""

from __future__ import annotations

import cv2
import numpy as np

from main import PreprocessResult, restore_internal_holes
from sam2_segment import load_image_bgr


# LAB b* 減 128 後的門檻: >= 此值視為「暖色 = 陶瓷片」
CERAMIC_B_THRESHOLD = 4
MORPH_KERNEL = 15
# 內部裂痕/孔洞面積大於此值就保留 (小於的視為分割雜訊)
CRACK_MIN_AREA = 150


def segment_ceramic(path: str, scale: float = 0.25,
                    b_threshold: int = CERAMIC_B_THRESHOLD) -> PreprocessResult:
    """
    以 LAB b* 通道切出照片中的陶瓷片，回傳與 main.extract_contour 相同格式的結果。

    scale: 縮放比例。4032x3024 的原圖直接跑 ICP 太慢，縮小到 1/4 已足夠解析缺角，
           且所有量測 (px) 都在同一個縮放座標系下比較，不影響損耗% 的相對意義。
    """
    image = load_image_bgr(path)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    warmth = lab[:, :, 2] - 128

    mask = ((warmth >= b_threshold) * 255).astype(np.uint8)
    mask = cv2.medianBlur(mask, 9)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
    # 先開運算切斷金屬反光造成的細碎連通，再取最大連通元件 = 陶瓷片本體
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n_labels <= 1:
        raise RuntimeError(f"{path}: 找不到任何暖色區域，請調整 b_threshold")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = ((labels == largest) * 255).astype(np.uint8)
    before_close = mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    # 15px kernel 跑 3 次會把陶瓷片內部的裂痕整條填掉，
    # 這裡把「完全被材料包圍」且夠大的洞挖回來，否則裂痕根本進不了後面的比對。
    mask = restore_internal_holes(mask, before_close, CRACK_MIN_AREA)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError(f"{path}: 遮罩內找不到輪廓")
    largest_contour = max(contours, key=cv2.contourArea)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return PreprocessResult(
        image=image, gray=gray, mask=mask,
        contour=largest_contour.reshape(-1, 2).astype(np.float64),
        contour_raw=largest_contour,
    )
