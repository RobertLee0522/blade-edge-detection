"""
點擊式互動分割 (傳統影像處理版，效果類似 SAM 但不需要模型/GPU)。

原理:
  1. mean-shift 濾波 (cv2.pyrMeanShiftFiltering) 把整張影像的顏色/紋理攤平成
     大片近似單一顏色的區塊 (視覺上有點像「把整張圖分割成好幾個區域」)。
  2. 使用者在影像上點一下，從該點做 flood fill (cv2.floodFill)，
     在 mean-shift 後的影像上抓出顏色相近、且與該點相連的整塊區域。
  3 (可選). 用抓到的區域當作種子，跑 GrabCut 在原始影像上細修邊界。
  4. 從最終遮罩取出外輪廓，回傳與 main.PreprocessResult 相容的結構，
     可以直接接到後續的 ROI/對齊/缺陷偵測流程。

這個方法特別適合「待測物體顏色與背景有明顯色相差異」的情況 (例如米色陶瓷
片 vs 灰階金屬/牆面)；如果背景顏色跟物體很接近，效果會變差，這時可以調整
mean-shift 參數或改用 main.py 的閾值二值化法。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SegmentResult:
    image: np.ndarray          # 原始影像 (BGR, 已依 EXIF 校正方向)
    gray: np.ndarray
    mask: np.ndarray           # 二值化遮罩 (0/255)，選取區域為 255
    contour: np.ndarray        # 選取區域的外輪廓點座標, shape (N, 2), float64
    contour_raw: np.ndarray    # cv2.findContours 原始輸出


def mean_shift_segment(image_bgr: np.ndarray, spatial_radius: int = 12,
                        color_radius: int = 25, max_level: int = 1) -> np.ndarray:
    """把影像做 mean-shift 濾波，顏色/紋理相近的區域會被攤平成同一片顏色。"""
    return cv2.pyrMeanShiftFiltering(image_bgr, sp=spatial_radius, sr=color_radius,
                                      maxLevel=max_level)


def flood_select(shifted_bgr: np.ndarray, x: int, y: int, tolerance: int = 8) -> np.ndarray:
    """
    以 (x, y) 為種子點，在 mean-shift 後的影像上做 flood fill，
    回傳二值化遮罩 (0/255)，255 代表與種子點顏色相近且連通的區域。
    """
    h, w = shifted_bgr.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"點擊座標超出影像範圍: ({x},{y}), 影像大小 {w}x{h}")

    mask = np.zeros((h + 2, w + 2), np.uint8)
    diff = (tolerance, tolerance, tolerance)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    seed_img = shifted_bgr.copy()
    cv2.floodFill(seed_img, mask, (int(x), int(y)), (0, 255, 0), diff, diff, flags)
    return mask[1:-1, 1:-1]


def clean_mask(mask: np.ndarray, morph_kernel: int = 7) -> np.ndarray:
    """形態學清理: 補小洞、去小雜點。"""
    k = morph_kernel if morph_kernel % 2 == 1 else morph_kernel + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    return cleaned


def refine_with_grabcut(image_bgr: np.ndarray, seed_mask: np.ndarray,
                         iterations: int = 5, erode_for_sure_fg: int = 15) -> np.ndarray:
    """
    用 seed_mask (0/255) 當作初始前景種子，跑 GrabCut 細修邊界。
    seed_mask 內縮一圈當作「確定前景」，其餘區域當作「可能前景/背景」，
    讓 GrabCut 依據顏色分布統計微調出更貼合真實邊界的遮罩。
    """
    h, w = image_bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[seed_mask > 0] = cv2.GC_PR_FGD

    if erode_for_sure_fg > 0:
        kernel = np.ones((erode_for_sure_fg, erode_for_sure_fg), np.uint8)
        sure_fg = cv2.erode(seed_mask, kernel)
        gc_mask[sure_fg > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, gc_mask, None, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_MASK)

    return np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def largest_contour_containing_point(mask: np.ndarray, x: int, y: int, min_area: float = 200.0):
    """從遮罩中找出包含 (x,y) 的連通區域，回傳其外輪廓 (若該點不在任何前景區域內則報錯)。"""
    num_labels, labels = cv2.connectedComponents(mask)
    label_at_click = labels[y, x]
    if label_at_click == 0:
        raise RuntimeError("點擊位置不在任何選取區域內，請調整容忍度參數或換一個點重試。")

    component_mask = (labels == label_at_click).astype(np.uint8) * 255
    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not candidates:
        raise RuntimeError(f"選取區域面積太小 (< {min_area} px^2)，請調整參數重試。")

    largest = max(candidates, key=cv2.contourArea)
    final_mask = np.zeros_like(mask)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return final_mask, largest


def segment_from_click(image_bgr: np.ndarray, shifted_bgr: np.ndarray, x: int, y: int,
                        tolerance: int = 8, use_grabcut: bool = False,
                        min_area: float = 200.0) -> SegmentResult:
    """
    整合流程: flood fill 選取 -> 清理 -> (可選) GrabCut 細修 -> 取最大連通外輪廓。
    shifted_bgr 建議在影像載入時預先算好 (mean_shift_segment)、快取起來，
    這樣每次點擊只需要重跑 flood fill，不需要重跑耗時的 mean-shift。
    """
    raw_mask = flood_select(shifted_bgr, x, y, tolerance=tolerance)
    mask = clean_mask(raw_mask)

    if use_grabcut:
        mask = refine_with_grabcut(image_bgr, mask)
        mask = clean_mask(mask, morph_kernel=5)

    final_mask, contour_raw = largest_contour_containing_point(mask, x, y, min_area=min_area)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    contour_pts = contour_raw.reshape(-1, 2).astype(np.float64)

    return SegmentResult(
        image=image_bgr, gray=gray, mask=final_mask,
        contour=contour_pts, contour_raw=contour_raw,
    )
