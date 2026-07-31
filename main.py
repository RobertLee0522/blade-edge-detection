"""
陶瓷刀刃缺角/裂痕影像比對檢測 -- 單檔案整合版。

輸入「標準品」與「待測樣品」兩張影像，依序完成:
  1. 分割與輪廓擷取
       - 真實照片: 用 SAM2 點擊式分割 (見 sam2_segment.py)
       - 合成測試圖/乾淨單色背景: 用本檔模組1 的灰階閾值分割
  2. ROI 選取 (讀取既有定義 / 指定矩形 / 互動式框選)
  3. 影像對齊 (ORB+RANSAC 與 PCA+ICP 兩種方法，自動比較選優)
  4. 缺陷偵測 (僅用輪廓幾何座標偏差，不看像素顏色/亮度，自動排除表面汙漬)
  5. 損耗百分比計算與 matplotlib 視覺化疊圖

所有關鍵參數集中在最上方的 Config 區塊，方便之後用真實刀片照片反覆調校。

用法 (真實照片，SAM2 分割 -- 需在 sam2 conda 環境下執行):
    python main.py --golden golden.jpg --sample sample.jpg \
        --golden-click 604,1612 \
        --roi roi_defs/blade_roi.json --roi-rect 100,50,80,200 \
        --out output/result.png

    --golden-click 是「點在待測物體上」的座標，可先用 gui.py 點一下確認位置。

用法 (合成測試圖，不需要 GPU/SAM2):
    python main.py --golden a.png --sample b.png --segmenter threshold \
        --roi-rect 100,50,80,200
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# =============================================================================
# 1. Config -- 所有可調參數集中於此
# =============================================================================

@dataclass
class PreprocessConfig:
    blur_kernel: int = 5
    threshold_method: str = "otsu"           # "otsu" 或 "adaptive"
    adaptive_block_size: int = 51
    adaptive_c: int = 5
    # 若物體比背景暗，設 True (例如深色刀刃在亮背景上); 若物體比背景亮則設 False
    invert_binary: bool = True
    morph_kernel: int = 5
    morph_open_iter: int = 1
    morph_close_iter: int = 2
    min_contour_area: float = 500.0


@dataclass
class ResampleConfig:
    n_points: int = 2000                      # 輪廓等弧長重新取樣點數


@dataclass
class AlignmentConfig:
    orb_n_features: int = 2000
    orb_ratio_test: float = 0.75
    ransac_reproj_threshold: float = 5.0
    orb_min_inliers: int = 8
    icp_max_iterations: int = 60
    icp_tolerance: float = 1e-4
    icp_outlier_reject_distance: float = 60.0
    icp_sample_points: int = 400


@dataclass
class DefectDetectionConfig:
    smoothing_window: int = 15                # 偏差平滑用的移動平均窗口 (取樣點數)
    min_deviation_px: float = 3.0              # 判定為缺陷的最小幾何偏差 (像素)
    min_defect_length_points: int = 6          # 判定為缺陷區段的最小長度 (取樣點數)
    nearest_point_search_window: int = 80      # 對應點搜尋窗口 (前後各多少點)


@dataclass
class EvaluationConfig:
    method: str = "area"                       # "area" 或 "length"
    reference_depth_px: float = 40.0           # "area" 法用的基準深度 (像素)


@dataclass
class AutoMatchConfig:
    """樣品自動比對: 只點標準品，程式自動在樣品圖中找出同一個物體。"""
    # 在樣品圖上灑 grid_n x grid_n 個提示點，每點取 SAM2 的全部候選 mask
    grid_n: int = 8
    # 面積與標準品相差太多的候選直接淘汰 (倍率下限/上限)
    min_area_ratio: float = 0.4
    max_area_ratio: float = 2.5
    # 去重: 面積差異 < 此比例且形心距離 < 影像寬度 * 此比例，視為同一個物體
    dedupe_area_tol: float = 0.04
    dedupe_centroid_frac: float = 0.03
    # 用 cv2.matchShapes 粗排後，只對前 K 名跑真正的對齊 (較耗時)
    align_top_k: int = 4
    # 最佳候選的對齊殘差若仍超過此值，視為「找不到可信的對應物體」
    max_residual_px: float = 30.0


@dataclass
class Config:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    resample: ResampleConfig = field(default_factory=ResampleConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    defect: DefectDetectionConfig = field(default_factory=DefectDetectionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    auto_match: AutoMatchConfig = field(default_factory=AutoMatchConfig)


DEFAULT_CONFIG = Config()


# =============================================================================
# 2. 輪廓共用工具 (等弧長重取樣 / 法向量 / 最近點查詢 / 平滑)
# =============================================================================

def polygon_signed_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def ensure_ccw(points: np.ndarray) -> np.ndarray:
    area = polygon_signed_area(points)
    if area < 0:
        return points[::-1].copy()
    return points.copy()


def cumulative_arclength(points: np.ndarray, closed: bool = True):
    diffs = np.diff(points, axis=0, append=points[:1] if closed else points[-1:])
    seg_len = np.sqrt(np.sum(diffs ** 2, axis=1))
    if not closed:
        seg_len[-1] = 0.0
    cum = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
    return cum, seg_len


def resample_closed_contour(points: np.ndarray, n_points: int) -> np.ndarray:
    """將封閉輪廓依等弧長重新取樣為 n_points 個點。"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("輪廓點數過少，無法重新取樣")

    cum, seg_len = cumulative_arclength(points, closed=True)
    total_len = cum[-1] + seg_len[-1]
    if total_len <= 1e-9:
        raise ValueError("輪廓總弧長接近 0，可能是無效輪廓")

    targets = np.linspace(0.0, total_len, n_points, endpoint=False)
    idx = np.searchsorted(cum, targets, side="right") - 1
    idx = np.clip(idx, 0, len(points) - 1)

    seg_start = points[idx]
    next_idx = (idx + 1) % len(points)
    seg_end = points[next_idx]
    seg_start_len = cum[idx]
    denom = np.where(seg_len[idx] < 1e-9, 1.0, seg_len[idx])
    t = (targets - seg_start_len) / denom
    t = np.clip(t, 0.0, 1.0)[:, None]

    return seg_start + t * (seg_end - seg_start)


def canonical_resample(points: np.ndarray, n_points: int, centroid: np.ndarray = None):
    """
    標準化等弧長重新取樣: 強制 CCW 方向 -> 等弧長取樣 -> 將 index 0 對齊到
    「相對形心角度最接近 0 (+x 方向)」的點。只要兩輪廓已對齊到同一座標系，
    標準起點就會落在對應的物理位置附近，讓 ROI 索引區間可套用到不同影像。
    """
    points = ensure_ccw(np.asarray(points, dtype=np.float64))
    resampled = resample_closed_contour(points, n_points)

    if centroid is None:
        centroid = resampled.mean(axis=0)

    rel = resampled - centroid
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    start_idx = int(np.argmin(np.abs(angles)))
    resampled = np.roll(resampled, -start_idx, axis=0)
    return resampled, centroid


def compute_tangents_normals(points: np.ndarray):
    """計算封閉輪廓 (CCW) 每個點的單位切線與單位外法向量 (校正後保證指向外側)。"""
    prev_pts = np.roll(points, 1, axis=0)
    next_pts = np.roll(points, -1, axis=0)
    tangents = next_pts - prev_pts
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    tangents = tangents / norms

    normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)

    centroid = points.mean(axis=0)
    outward = points - centroid
    dot = np.sum(normals * outward, axis=1)
    normals[dot < 0] *= -1.0

    return tangents, normals


def nearest_points_bruteforce(query_pts: np.ndarray, target_pts: np.ndarray):
    """向量化最近點查詢 (純幾何歐氏距離)，僅使用 NumPy。"""
    query_pts = np.asarray(query_pts, dtype=np.float64)
    target_pts = np.asarray(target_pts, dtype=np.float64)

    batch = 500
    n_q = len(query_pts)
    nearest_idx = np.empty(n_q, dtype=np.int64)
    nearest_dist = np.empty(n_q, dtype=np.float64)

    for start in range(0, n_q, batch):
        end = min(start + batch, n_q)
        chunk = query_pts[start:end]
        diff = chunk[:, None, :] - target_pts[None, :, :]
        dist2 = np.sum(diff ** 2, axis=2)
        idx = np.argmin(dist2, axis=1)
        nearest_idx[start:end] = idx
        nearest_dist[start:end] = np.sqrt(dist2[np.arange(end - start), idx])

    return nearest_idx, nearest_dist


def nearest_point_windowed(query_pt: np.ndarray, target_pts: np.ndarray,
                            center_idx: int, window: int):
    """只在 center_idx 前後 window 範圍內 (環狀索引) 找最近點，避免誤配到輪廓另一側。"""
    n = len(target_pts)
    idxs = (np.arange(center_idx - window, center_idx + window + 1)) % n
    candidates = target_pts[idxs]
    dist2 = np.sum((candidates - query_pt[None, :]) ** 2, axis=1)
    best = np.argmin(dist2)
    return int(idxs[best]), float(np.sqrt(dist2[best]))


def smooth_linear(signal: np.ndarray, window: int) -> np.ndarray:
    """對非環狀 (線段) 一維訊號做移動平均平滑，邊界以邊緣值延伸 (edge padding)。"""
    if window <= 1:
        return signal.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def find_true_runs(mask: np.ndarray, min_length: int = 1):
    """在 1D 布林陣列 (線段，非環狀) 中找出長度 >= min_length 的連續 True 區段。"""
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if (j - i + 1) >= min_length:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def roi_index_slice(n_points: int, start_idx: int, end_idx: int):
    """回傳 ROI 在環狀索引陣列中的索引列表 (支援 wraparound)。"""
    if start_idx <= end_idx:
        return np.arange(start_idx, end_idx + 1)
    return np.concatenate([np.arange(start_idx, n_points), np.arange(0, end_idx + 1)])


# =============================================================================
# 3. 模組 1: 影像前處理與輪廓擷取 (灰階閾值分割)
#
# 注意: 真實照片請改用 SAM2 分割 (sam2_segment.py)。這裡的閾值分割只適用於
# 「背景單一均勻、與待測物體有明顯亮度對比」的情況 (例如 synthetic_data.py
# 產生的合成測試圖)，實測在真實照片上無法把陶瓷片與金屬治具乾淨分離。
# 保留它是為了讓 test_pipeline.py 的幾何驗收測試能在沒有 GPU/SAM2 的環境跑。
# =============================================================================

@dataclass
class PreprocessResult:
    image: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    contour: np.ndarray
    contour_raw: np.ndarray


def _binarize(gray: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    k = cfg.blur_kernel if cfg.blur_kernel % 2 == 1 else cfg.blur_kernel + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    if cfg.threshold_method == "otsu":
        thresh_type = cv2.THRESH_BINARY_INV if cfg.invert_binary else cv2.THRESH_BINARY
        _, mask = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)
    elif cfg.threshold_method == "adaptive":
        thresh_type = cv2.THRESH_BINARY_INV if cfg.invert_binary else cv2.THRESH_BINARY
        block_size = cfg.adaptive_block_size
        if block_size % 2 == 0:
            block_size += 1
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type,
            block_size, cfg.adaptive_c,
        )
    else:
        raise ValueError(f"未知的 threshold_method: {cfg.threshold_method}")

    return mask


def _clean_mask(mask: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    k = cfg.morph_kernel if cfg.morph_kernel % 2 == 1 else cfg.morph_kernel + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    cleaned = mask
    if cfg.morph_open_iter > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=cfg.morph_open_iter)
    if cfg.morph_close_iter > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=cfg.morph_close_iter)
    return cleaned


def extract_contour(image_path_or_array, cfg: PreprocessConfig = None) -> PreprocessResult:
    cfg = cfg or DEFAULT_CONFIG.preprocess

    if isinstance(image_path_or_array, str):
        image = cv2.imread(image_path_or_array, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"無法讀取影像: {image_path_or_array}")
    else:
        image = image_path_or_array.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    mask = _binarize(gray, cfg)
    mask = _clean_mask(mask, cfg)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("找不到任何輪廓，請檢查前處理參數 (threshold/morphology)")

    candidates = [c for c in contours if cv2.contourArea(c) >= cfg.min_contour_area]
    if not candidates:
        raise RuntimeError(
            f"找不到面積 >= {cfg.min_contour_area} 的輪廓，"
            "請調整 config.preprocess.min_contour_area 或前處理參數"
        )

    largest = max(candidates, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)
    img_h, img_w = gray.shape[:2]
    if w >= 0.98 * img_w and h >= 0.98 * img_h:
        raise RuntimeError(
            "偵測到的輪廓幾乎涵蓋整張影像，很可能是背景/前景二值化極性選錯了。"
            "請嘗試切換 config.preprocess.invert_binary (True/False) 後重試。"
        )

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    contour_pts = largest.reshape(-1, 2).astype(np.float64)

    return PreprocessResult(
        image=image, gray=gray, mask=clean_mask,
        contour=contour_pts, contour_raw=largest,
    )


def draw_contour_overlay(image: np.ndarray, contour: np.ndarray, color=(0, 255, 0), thickness=2):
    vis = image.copy()
    pts = contour.reshape(-1, 1, 2).astype(np.int32)
    cv2.drawContours(vis, [pts], -1, color, thickness)
    return vis


# =============================================================================
# 4. 模組 2: 標準品 ROI 選取工具
# =============================================================================

@dataclass
class RoiDefinition:
    n_points: int
    start_idx: int
    end_idx: int
    rect: list
    image_size: list

    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(path: str) -> "RoiDefinition":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return RoiDefinition(**data)


def _longest_circular_true_run(sel: np.ndarray):
    """在環狀布林陣列中找出最長的連續 True 區段，回傳 (start_idx, end_idx) (含端點)。"""
    n = len(sel)
    if not sel.any():
        raise ValueError("矩形範圍內沒有任何輪廓點，請重新框選")
    if sel.all():
        return 0, n - 1

    false_positions = np.where(~sel)[0]
    cut = false_positions[0]
    rolled = np.roll(sel, -cut)

    best_len = 0
    best_start = 0
    cur_len = 0
    cur_start = None
    for i, v in enumerate(rolled):
        if v:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0

    start_idx = (best_start + cut) % n
    end_idx = (best_start + best_len - 1 + cut) % n
    return int(start_idx), int(end_idx)


def create_roi_from_rect(contour: np.ndarray, rect, image_size,
                          resample_cfg: ResampleConfig = None) -> RoiDefinition:
    """以矩形 (x, y, w, h) 在標準品輪廓上定義 ROI (適合自動化腳本呼叫)。"""
    resample_cfg = resample_cfg or DEFAULT_CONFIG.resample
    x, y, w, h = rect

    resampled, _ = canonical_resample(contour, resample_cfg.n_points)
    sel = ((resampled[:, 0] >= x) & (resampled[:, 0] <= x + w) &
           (resampled[:, 1] >= y) & (resampled[:, 1] <= y + h))

    start_idx, end_idx = _longest_circular_true_run(sel)

    return RoiDefinition(
        n_points=resample_cfg.n_points, start_idx=start_idx, end_idx=end_idx,
        rect=[float(x), float(y), float(w), float(h)],
        image_size=[int(image_size[0]), int(image_size[1])],
    )


def roi_points_on_contour(contour: np.ndarray, roi: RoiDefinition):
    """把 ROI 定義套用到任一輪廓上 (標準品自己或已對齊的樣品輪廓)。"""
    resampled, centroid = canonical_resample(contour, roi.n_points)
    indices = roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)
    return resampled[indices], indices, resampled


class _RectSelector:
    """互動式滑鼠拖曳矩形選取 (需要顯示器/GUI 環境)。"""

    def __init__(self, window_name, image):
        self.window_name = window_name
        self.image = image
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.rect = None

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            x0, y0 = self.start_point
            x1, y1 = self.end_point
            self.rect = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))

    def run(self):
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            vis = self.image.copy()
            if self.start_point and self.end_point:
                cv2.rectangle(vis, self.start_point, self.end_point, (0, 255, 255), 2)
            cv2.putText(vis, "Drag to select ROI rect, press ENTER to confirm, ESC to cancel",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key == 13:
                break
            if key == 27:
                self.rect = None
                break

        cv2.destroyWindow(self.window_name)
        return self.rect


def select_roi_interactive(image: np.ndarray, contour: np.ndarray,
                            resample_cfg: ResampleConfig = None) -> RoiDefinition:
    """開啟 OpenCV 視窗，讓使用者拖曳框選 ROI 矩形 (需有顯示器)。"""
    vis = image.copy()
    cv2.drawContours(vis, [contour.reshape(-1, 1, 2).astype(np.int32)], -1, (0, 255, 0), 2)

    selector = _RectSelector("Select Golden Sample ROI", vis)
    rect = selector.run()
    if rect is None or rect[2] == 0 or rect[3] == 0:
        raise RuntimeError("使用者取消選取，或框選矩形無效")

    h, w = image.shape[:2]
    return create_roi_from_rect(contour, rect, (w, h), resample_cfg)


# =============================================================================
# 5. 模組 3: 影像對齊 (Registration)
# =============================================================================

def to_3x3(M: np.ndarray) -> np.ndarray:
    out = np.eye(3, dtype=np.float64)
    out[:2, :] = M
    return out


def to_2x3(M: np.ndarray) -> np.ndarray:
    return M[:2, :].astype(np.float64)


def compose_affine(M_outer: np.ndarray, M_inner: np.ndarray) -> np.ndarray:
    """回傳先套用 M_inner 再套用 M_outer 的合併轉換 (2x3)。"""
    return to_2x3(to_3x3(M_outer) @ to_3x3(M_inner))


def invert_affine(M: np.ndarray) -> np.ndarray:
    return to_2x3(np.linalg.inv(to_3x3(M)))


def transform_points(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.transform(points, M).reshape(-1, 2)


def identity_affine() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """估計把 src 對應到 dst 的相似轉換 (旋轉+等向縮放+平移): dst ≈ c * R @ src + t"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n, dim = src.shape

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    sigma = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(sigma)

    S = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0

    R = U @ S @ Vt

    if with_scale:
        var_src = np.sum(src_c ** 2) / n
        c = np.trace(np.diag(D) @ S) / var_src if var_src > 1e-12 else 1.0
    else:
        c = 1.0

    t = mu_dst - c * (R @ mu_src)

    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = c * R
    M[:, 2] = t
    return M


@dataclass
class AlignmentResult:
    method: str
    matrix: np.ndarray
    residual: float
    success: bool
    details: dict = field(default_factory=dict)


def resample_plain(points: np.ndarray, n_points: int) -> np.ndarray:
    return resample_closed_contour(points, n_points)


def _residual_after_transform(sample_contour: np.ndarray, golden_contour: np.ndarray,
                               M: np.ndarray, n_points: int = 1000) -> float:
    sample_rs = resample_plain(sample_contour, n_points)
    golden_rs = resample_plain(golden_contour, n_points)
    transformed = transform_points(sample_rs, M)
    _, dist = nearest_points_bruteforce(transformed, golden_rs)
    return float(np.mean(dist))


def align_orb_ransac(sample_gray: np.ndarray, golden_gray: np.ndarray,
                      sample_mask: Optional[np.ndarray], golden_mask: Optional[np.ndarray],
                      sample_contour: np.ndarray, golden_contour: np.ndarray,
                      cfg: AlignmentConfig = None) -> AlignmentResult:
    """方法 A: ORB 特徵點比對 + RANSAC 估計相似轉換。"""
    cfg = cfg or DEFAULT_CONFIG.alignment

    orb = cv2.ORB_create(nfeatures=cfg.orb_n_features)
    kp1, des1 = orb.detectAndCompute(sample_gray, sample_mask)
    kp2, des2 = orb.detectAndCompute(golden_gray, golden_mask)

    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return AlignmentResult("orb_ransac", identity_affine(), np.inf, False,
                                {"reason": "特徵點不足"})

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < cfg.orb_ratio_test * n.distance:
            good.append(m)

    if len(good) < cfg.orb_min_inliers:
        return AlignmentResult("orb_ransac", identity_affine(), np.inf, False,
                                {"reason": f"比對點不足 ({len(good)} < {cfg.orb_min_inliers})"})

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC,
        ransacReprojThreshold=cfg.ransac_reproj_threshold,
    )

    if M is None:
        return AlignmentResult("orb_ransac", identity_affine(), np.inf, False,
                                {"reason": "estimateAffinePartial2D 失敗"})

    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if n_inliers < cfg.orb_min_inliers:
        return AlignmentResult("orb_ransac", identity_affine(), np.inf, False,
                                {"reason": f"RANSAC 內點不足 ({n_inliers} < {cfg.orb_min_inliers})"})

    residual = _residual_after_transform(sample_contour, golden_contour, M)
    return AlignmentResult("orb_ransac", M, residual, True,
                            {"n_matches": len(good), "n_inliers": n_inliers})


def _principal_axis(points: np.ndarray):
    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    return centroid, principal


def _coarse_similarity_candidates(sample_contour: np.ndarray, golden_contour: np.ndarray):
    """依主軸方向估計兩個候選初始相似轉換 (旋轉方向有 180 度歧義，各留一個候選)。"""
    centroid_s, axis_s = _principal_axis(sample_contour)
    centroid_g, axis_g = _principal_axis(golden_contour)

    angle_s = np.arctan2(axis_s[1], axis_s[0])
    angle_g = np.arctan2(axis_g[1], axis_g[0])

    area_s = abs(polygon_signed_area(sample_contour))
    area_g = abs(polygon_signed_area(golden_contour))
    scale = np.sqrt(area_g / area_s) if area_s > 1e-9 else 1.0

    candidates = []
    for flip in (0.0, np.pi):
        theta = (angle_g - angle_s) + flip
        R = scale * np.array([[np.cos(theta), -np.sin(theta)],
                               [np.sin(theta), np.cos(theta)]])
        t = centroid_g - R @ centroid_s
        M = np.zeros((2, 3), dtype=np.float64)
        M[:, :2] = R
        M[:, 2] = t
        candidates.append(M)
    return candidates


def align_pca_icp(sample_contour: np.ndarray, golden_contour: np.ndarray,
                   cfg: AlignmentConfig = None) -> AlignmentResult:
    """方法 B: 形心+主軸粗對齊，再用 ICP 細部微調 (純幾何，不需紋理)。"""
    cfg = cfg or DEFAULT_CONFIG.alignment

    golden_dense = resample_plain(golden_contour, max(cfg.icp_sample_points * 4, 800))
    sample_sparse = resample_plain(sample_contour, cfg.icp_sample_points)

    candidates = _coarse_similarity_candidates(sample_contour, golden_contour)

    best_M = None
    best_residual = np.inf
    for M0 in candidates:
        transformed = transform_points(sample_sparse, M0)
        _, dist = nearest_points_bruteforce(transformed, golden_dense)
        r = float(np.mean(dist))
        if r < best_residual:
            best_residual = r
            best_M = M0

    M = best_M
    prev_residual = best_residual
    iterations_run = 0

    for it in range(cfg.icp_max_iterations):
        transformed = transform_points(sample_sparse, M)
        idx, dist = nearest_points_bruteforce(transformed, golden_dense)

        keep = dist < cfg.icp_outlier_reject_distance
        if np.sum(keep) < 3:
            break

        matched_golden = golden_dense[idx[keep]]
        src_subset = sample_sparse[keep]

        M_new = umeyama_similarity(src_subset, matched_golden, with_scale=True)

        transformed_new = transform_points(sample_sparse, M_new)
        _, dist_new = nearest_points_bruteforce(transformed_new, golden_dense)
        residual_new = float(np.mean(dist_new))

        iterations_run = it + 1
        if residual_new > prev_residual + 1e-9:
            break

        M = M_new
        if abs(prev_residual - residual_new) < cfg.icp_tolerance:
            prev_residual = residual_new
            break
        prev_residual = residual_new

    final_residual = _residual_after_transform(sample_contour, golden_contour, M)
    return AlignmentResult("pca_icp", M, final_residual, True, {"iterations": iterations_run})


def compare_and_align(sample_gray: np.ndarray, golden_gray: np.ndarray,
                       sample_mask: np.ndarray, golden_mask: np.ndarray,
                       sample_contour: np.ndarray, golden_contour: np.ndarray,
                       cfg: AlignmentConfig = None, method: str = "auto"):
    """
    method: "auto" (兩種都跑，挑殘差較小者), "orb", "icp"
    回傳 (best_result, all_results_dict)
    """
    cfg = cfg or DEFAULT_CONFIG.alignment
    results = {}

    if method in ("auto", "orb"):
        try:
            results["orb_ransac"] = align_orb_ransac(
                sample_gray, golden_gray, sample_mask, golden_mask,
                sample_contour, golden_contour, cfg,
            )
        except Exception as e:
            results["orb_ransac"] = AlignmentResult("orb_ransac", identity_affine(), np.inf,
                                                      False, {"reason": str(e)})

    if method in ("auto", "icp"):
        try:
            results["pca_icp"] = align_pca_icp(sample_contour, golden_contour, cfg)
        except Exception as e:
            results["pca_icp"] = AlignmentResult("pca_icp", identity_affine(), np.inf,
                                                   False, {"reason": str(e)})

    successful = {k: v for k, v in results.items() if v.success}
    if not successful:
        raise RuntimeError(
            "所有對齊方法皆失敗: " +
            "; ".join(f"{k}: {v.details.get('reason', '未知錯誤')}" for k, v in results.items())
        )

    best_key = min(successful, key=lambda k: successful[k].residual)
    return results[best_key], results


# =============================================================================
# 6. 模組 4: 缺陷偵測 (僅限 ROI 範圍內，只用幾何座標，不用像素顏色)
# =============================================================================

@dataclass
class DefectSegment:
    local_start: int
    local_end: int
    arc_length_px: float
    area_px2: float
    max_deviation_px: float


@dataclass
class DefectResult:
    roi_indices: np.ndarray
    golden_roi_pts: np.ndarray
    sample_matched_pts: np.ndarray
    deviation_raw: np.ndarray
    deviation_smoothed: np.ndarray
    ds_px: float
    defect_segments: List[DefectSegment] = field(default_factory=list)

    @property
    def total_defect_area_px2(self) -> float:
        return float(sum(s.area_px2 for s in self.defect_segments))

    @property
    def total_defect_arclength_px(self) -> float:
        return float(sum(s.arc_length_px for s in self.defect_segments))

    @property
    def roi_arclength_px(self) -> float:
        return self.ds_px * len(self.roi_indices)


def detect_defects(golden_contour: np.ndarray, sample_contour_aligned: np.ndarray,
                    roi: RoiDefinition, cfg: DefectDetectionConfig = None) -> DefectResult:
    """
    golden_contour: 標準品原始輪廓點
    sample_contour_aligned: 已透過 transform_points 轉換到標準品座標系的樣品輪廓點
    roi: 定義於標準品座標系上的 RoiDefinition

    逐點沿標準品輪廓外法向量方向，找樣品輪廓上對應的最近點 (限制搜尋窗口)，
    有號偏差 = (標準點 - 樣品對應點) 投影到外法向量，> 0 代表材料缺損。
    """
    cfg = cfg or DEFAULT_CONFIG.defect

    golden_resampled, _ = canonical_resample(golden_contour, roi.n_points)
    sample_resampled, _ = canonical_resample(sample_contour_aligned, roi.n_points)

    _, golden_normals = compute_tangents_normals(golden_resampled)

    indices = roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)
    m = len(indices)

    golden_roi_pts = golden_resampled[indices]
    roi_normals = golden_normals[indices]

    matched_pts = np.empty((m, 2), dtype=np.float64)
    raw_deviation = np.empty(m, dtype=np.float64)

    for k in range(m):
        g_idx = int(indices[k])
        g_pt = golden_resampled[g_idx]
        nn_idx, _ = nearest_point_windowed(
            g_pt, sample_resampled, center_idx=g_idx,
            window=cfg.nearest_point_search_window,
        )
        s_pt = sample_resampled[nn_idx]
        matched_pts[k] = s_pt
        raw_deviation[k] = float(np.dot(g_pt - s_pt, roi_normals[k]))

    smoothed = smooth_linear(raw_deviation, cfg.smoothing_window)

    cum, seg_len = cumulative_arclength(golden_resampled, closed=True)
    total_arclength = cum[-1] + seg_len[-1]
    ds = total_arclength / roi.n_points

    above_thresh = smoothed > cfg.min_deviation_px
    runs = find_true_runs(above_thresh, min_length=cfg.min_defect_length_points)

    segments = []
    for (a, b) in runs:
        seg_dev = smoothed[a:b + 1]
        area = float(np.sum(seg_dev) * ds)
        arc_len = float((b - a + 1) * ds)
        segments.append(DefectSegment(
            local_start=a, local_end=b,
            arc_length_px=arc_len, area_px2=area,
            max_deviation_px=float(np.max(seg_dev)),
        ))

    return DefectResult(
        roi_indices=indices, golden_roi_pts=golden_roi_pts,
        sample_matched_pts=matched_pts, deviation_raw=raw_deviation,
        deviation_smoothed=smoothed, ds_px=ds, defect_segments=segments,
    )


# =============================================================================
# 7. 模組 5: 損耗百分比計算與視覺化
# =============================================================================

@dataclass
class LossResult:
    loss_percent: float
    method: str
    total_defect_area_px2: float
    total_defect_arclength_px: float
    roi_arclength_px: float
    reference_area_px2: float
    n_defect_segments: int


def compute_loss_percent(defect: DefectResult, cfg: EvaluationConfig = None) -> LossResult:
    """
    "area" 法 (預設): loss% = 偏差面積總和 / (ROI 弧長 * reference_depth_px) * 100
    "length" 法: loss% = 缺陷弧長總和 / ROI 弧長 * 100
    """
    cfg = cfg or DEFAULT_CONFIG.evaluation

    roi_arclength = defect.roi_arclength_px
    reference_area = roi_arclength * cfg.reference_depth_px

    if cfg.method == "area":
        numerator = defect.total_defect_area_px2
        denominator = reference_area if reference_area > 1e-9 else 1.0
        loss_percent = 100.0 * numerator / denominator
    elif cfg.method == "length":
        numerator = defect.total_defect_arclength_px
        denominator = roi_arclength if roi_arclength > 1e-9 else 1.0
        loss_percent = 100.0 * numerator / denominator
    else:
        raise ValueError(f"未知的 evaluation.method: {cfg.method}")

    return LossResult(
        loss_percent=float(loss_percent), method=cfg.method,
        total_defect_area_px2=defect.total_defect_area_px2,
        total_defect_arclength_px=defect.total_defect_arclength_px,
        roi_arclength_px=roi_arclength, reference_area_px2=reference_area,
        n_defect_segments=len(defect.defect_segments),
    )


def visualize_result(golden_full_contour: np.ndarray, sample_full_contour_aligned: np.ndarray,
                      defect: DefectResult, loss: LossResult,
                      out_path: str = "output/result.png", title_prefix: str = ""):
    """
    左圖: 全輪廓疊圖 (標準品綠線 / 樣品紅線)，ROI 範圍以黃色框標示
    右圖: ROI 局部放大，缺陷區段以橘色粗線高亮
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    ax = axes[0]
    g_full = np.vstack([golden_full_contour, golden_full_contour[:1]])
    s_full = np.vstack([sample_full_contour_aligned, sample_full_contour_aligned[:1]])
    ax.plot(g_full[:, 0], g_full[:, 1], color="green", linewidth=1.5, label="Golden (standard)")
    ax.plot(s_full[:, 0], s_full[:, 1], color="red", linewidth=1.0, alpha=0.7, label="Sample (aligned)")

    roi_pts = defect.golden_roi_pts
    x0, y0 = roi_pts.min(axis=0)
    x1, y1 = roi_pts.max(axis=0)
    margin = max(20.0, 0.15 * max(x1 - x0, y1 - y0))
    ax.add_patch(Rectangle((x0 - margin, y0 - margin), (x1 - x0) + 2 * margin,
                            (y1 - y0) + 2 * margin, fill=False, edgecolor="gold", linewidth=2))

    ax.set_title("Full contour overlay (ROI in yellow box)")
    ax.legend(loc="upper right", fontsize=8)
    ax.invert_yaxis()
    ax.set_aspect("equal")

    ax2 = axes[1]
    ax2.plot(defect.golden_roi_pts[:, 0], defect.golden_roi_pts[:, 1],
              color="green", linewidth=2, label="Golden edge (ROI)")
    ax2.plot(defect.sample_matched_pts[:, 0], defect.sample_matched_pts[:, 1],
              color="red", linewidth=1.5, alpha=0.8, label="Sample edge (ROI)")

    for seg in defect.defect_segments:
        pts = defect.golden_roi_pts[seg.local_start:seg.local_end + 1]
        spts = defect.sample_matched_pts[seg.local_start:seg.local_end + 1]
        ax2.plot(pts[:, 0], pts[:, 1], color="orange", linewidth=4, alpha=0.8, solid_capstyle="round")
        ax2.plot(spts[:, 0], spts[:, 1], color="darkorange", linewidth=3, alpha=0.6, linestyle="--")

    ax2.set_xlim(x0 - margin, x1 + margin)
    ax2.set_ylim(y1 + margin, y0 - margin)
    ax2.set_aspect("equal")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.set_title(f"ROI defect detail — {loss.n_defect_segments} segment(s) highlighted")

    fig.suptitle(
        f"{title_prefix}Loss = {loss.loss_percent:.2f}%  "
        f"(method={loss.method}, defect_area={loss.total_defect_area_px2:.1f}px^2, "
        f"roi_arclen={loss.roi_arclength_px:.1f}px)",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# =============================================================================
# 8. 整合流程 (對齊 + 缺陷偵測 + 損耗比對，一次跑完) 與 CLI
# =============================================================================

def parse_rect(s: str):
    parts = [float(p) for p in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--roi-rect 需要 4 個以逗號分隔的數值: x,y,w,h")
    return tuple(parts)


def auto_find_matching_object(seg, golden_result, cfg: AutoMatchConfig = None,
                               progress=None):
    """
    在「目前 segmenter 已載入的樣品影像」中，自動找出與標準品輪廓對應的同一個物體。

    使用者只需要點標準品那一張，樣品這張由程式自動比對。作法:
      1. 在樣品影像上灑 grid_n x grid_n 個提示點，每個點取 SAM2 的全部候選 mask
         (重點: 不能只取分數最高的那個，正確的物體常常在第 2/3 個候選裡)
      2. 用面積比例快速淘汰明顯不對的候選，再依形心+面積去重
      3. 用 cv2.matchShapes 做形狀相似度粗排 (縮放/旋轉不變)
      4. 對前 K 名跑真正的輪廓對齊，用「對齊殘差」決定最終答案
         —— 殘差就是我們真正在意的指標，所以直接拿它當判準

    seg: 已 set_image(樣品影像) 的 Sam2Segmenter
    golden_result: 標準品的分割結果 (需有 .contour_raw / .contour / .mask / .gray)
    progress: 可選的 callable(str)，用來回報進度給 UI

    回傳 (best_result, residual, n_unique_candidates)
    """
    cfg = cfg or DEFAULT_CONFIG.auto_match

    def report(msg):
        if progress:
            progress(msg)

    predictor = seg.load_model()
    image = seg._image_bgr
    if image is None:
        raise RuntimeError("segmenter 尚未設定樣品影像，請先呼叫 set_image()。")

    h, w = image.shape[:2]
    g_contour = golden_result.contour_raw
    g_area = cv2.contourArea(g_contour)
    lo, hi = cfg.min_area_ratio * g_area, cfg.max_area_ratio * g_area

    # --- 1) 網格提示，收集所有候選 mask ---
    n = cfg.grid_n
    report(f"在樣品影像上灑 {n}x{n} 個提示點搜尋候選物體...")
    candidates = []
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            x, y = int(i / (n + 1) * w), int(j / (n + 1) * h)
            try:
                masks, scores, _ = predictor.predict(
                    point_coords=np.array([[x, y]]),
                    point_labels=np.array([1]),
                    multimask_output=True,
                )
            except Exception:
                continue
            for m, sc in zip(masks, scores):
                binary = (m.astype(np.uint8) * 255)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not contours:
                    continue
                c = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(c)
                if not (lo < area < hi):
                    continue
                M = cv2.moments(c)
                if M["m00"] < 1:
                    continue
                cen = (M["m10"] / M["m00"], M["m01"] / M["m00"])
                clean = np.zeros_like(binary)
                cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
                candidates.append({
                    "contour": c, "area": area, "cen": cen, "mask": clean,
                    "score": float(sc),
                    "shape": cv2.matchShapes(g_contour, c, cv2.CONTOURS_MATCH_I1, 0),
                })

    if not candidates:
        raise RuntimeError(
            "自動比對找不到任何面積相近的候選物體。\n"
            "請改成手動在樣品分頁點擊刀片，或調整 AutoMatchConfig 的面積比例範圍。"
        )

    # --- 2) 去重 (同一物體會被多個提示點選到)，保留形狀最像的那個 ---
    unique = []
    for c in sorted(candidates, key=lambda c: c["shape"]):
        dup = False
        for u in unique:
            area_close = abs(c["area"] - u["area"]) / max(c["area"], u["area"]) < cfg.dedupe_area_tol
            cen_close = np.hypot(c["cen"][0] - u["cen"][0],
                                  c["cen"][1] - u["cen"][1]) < cfg.dedupe_centroid_frac * w
            if area_close and cen_close:
                dup = True
                break
        if not dup:
            unique.append(c)

    report(f"找到 {len(unique)} 個候選物體，正在用輪廓對齊挑出最相符的...")

    # --- 3) 對形狀最像的前 K 名跑真正的對齊，用殘差決定 ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    best = None
    for c in unique[:cfg.align_top_k]:
        try:
            align, _ = compare_and_align(
                gray, golden_result.gray, c["mask"], golden_result.mask,
                c["contour"].reshape(-1, 2).astype(np.float64), golden_result.contour,
                method="icp",
            )
        except Exception:
            continue
        if best is None or align.residual < best[1]:
            best = (c, align.residual)

    if best is None:
        raise RuntimeError("自動比對的候選物體都無法完成對齊，請改用手動點擊。")

    c, residual = best
    if residual > cfg.max_residual_px:
        raise RuntimeError(
            f"自動比對找到的最佳候選對齊殘差仍高達 {residual:.1f}px "
            f"(門檻 {cfg.max_residual_px:.0f}px)，代表樣品圖中可能沒有對應的同一個物體。\n"
            "請改成手動在樣品分頁點擊刀片確認。"
        )

    result = seg.result_from_mask(c["mask"], c["score"])
    report(f"自動比對完成: 對齊殘差 {residual:.2f}px")
    return result, residual, len(unique)


def segment_images(golden_path: str, sample_path: str, segmenter: str = "sam2",
                    golden_click=None, sample_click=None, cfg: Config = None,
                    golden_result=None, sample_result=None):
    """
    取得標準品與樣品的輪廓。

    segmenter="sam2" (預設，真實照片用):
        用 SAM2 點擊式分割。必須提供 golden_click (x, y) = 點在標準品物體上的位置。
        sample_click 可省略 —— 省略時會自動在樣品影像中比對出同一個物體
        (見 auto_find_matching_object)，也就是「只點一張圖就能跑完」。

    golden_result / sample_result:
        已經算好的分割結果 (例如 GUI 上已經分割並確認過的)。給了就直接沿用，
        不再重算。這很重要: SAM2 的分割結果無法只靠一個座標重現
        (在某個 mask 的形心重新提示，得到的往往是另一個 mask)，
        所以呼叫端若已經有結果，一定要直接傳進來，避免畫面上看到的輪廓
        與實際拿去比對的輪廓不一致。

    segmenter="threshold" (僅供合成測試圖 / 乾淨單色背景使用):
        用模組1 的灰階閾值分割，不需要 GPU 與 SAM2 環境。
    """
    cfg = cfg or DEFAULT_CONFIG

    if golden_result is not None and sample_result is not None:
        return golden_result, sample_result

    if segmenter == "threshold":
        return (golden_result or extract_contour(golden_path, cfg.preprocess),
                sample_result or extract_contour(sample_path, cfg.preprocess))

    if segmenter != "sam2":
        raise ValueError(f"未知的 segmenter: {segmenter} (可用: sam2 / threshold)")

    if golden_result is None and golden_click is None:
        raise ValueError(
            "使用 SAM2 分割時必須提供 --golden-click x,y (點在待測物體上的位置)。"
            "可以先用 gui.py 開圖點一下確認要點哪裡 (或直接用 GUI 跑完整流程)。"
        )

    from sam2_segment import get_shared_segmenter, load_image_bgr

    seg = get_shared_segmenter()
    print(f"[SAM2] device={seg.device}, checkpoint={os.path.basename(seg.checkpoint)}")

    # --- 標準品: 依使用者點擊分割 ---
    if golden_result is not None:
        golden = golden_result
        print(f"[SAM2] {os.path.basename(golden_path)}: 沿用既有分割結果 "
              f"(輪廓點數={len(golden.contour)})")
    else:
        seg.set_image(load_image_bgr(golden_path))
        golden = seg.segment_from_click(int(golden_click[0]), int(golden_click[1]))
        print(f"[SAM2] {os.path.basename(golden_path)}: 點擊 "
              f"({int(golden_click[0])},{int(golden_click[1])}) -> "
              f"輪廓點數={len(golden.contour)}, score={golden.score:.4f}")

    # --- 樣品: 已有結果 > 指定座標 > 自動比對 ---
    if sample_result is not None:
        sample = sample_result
        print(f"[SAM2] {os.path.basename(sample_path)}: 沿用既有分割結果 "
              f"(輪廓點數={len(sample.contour)})")
    else:
        seg.set_image(load_image_bgr(sample_path))
        if sample_click is not None:
            sample = seg.segment_from_click(int(sample_click[0]), int(sample_click[1]))
            print(f"[SAM2] {os.path.basename(sample_path)}: 點擊 "
                  f"({int(sample_click[0])},{int(sample_click[1])}) -> "
                  f"輪廓點數={len(sample.contour)}, score={sample.score:.4f}")
        else:
            print(f"[SAM2] {os.path.basename(sample_path)}: 未指定點擊座標，自動比對中...")
            sample, residual, n_cand = auto_find_matching_object(
                seg, golden, cfg.auto_match, progress=lambda m: print(f"[AutoMatch] {m}"))
            print(f"[SAM2] {os.path.basename(sample_path)}: 自動比對成功 "
                  f"(從 {n_cand} 個候選中選出, 對齊殘差 {residual:.2f}px) -> "
                  f"輪廓點數={len(sample.contour)}")

    results = [golden, sample]

    return results[0], results[1]


def run_pipeline(golden_path: str, sample_path: str, roi_path: str = None,
                  roi_rect=None, method: str = "auto", out_path: str = "output/result.png",
                  cfg: Config = None, title_prefix: str = "",
                  segmenter: str = "sam2", golden_click=None, sample_click=None,
                  golden_result=None, sample_result=None):
    """
    一次跑完分割 -> ROI -> 對齊 -> 缺陷偵測 -> 損耗% -> 視覺化。

    golden_result / sample_result: 已算好的分割結果，給了就不重算
    (GUI 會用這個把畫面上確認過的輪廓直接帶進來，見 segment_images 說明)。
    """
    cfg = cfg or DEFAULT_CONFIG

    golden, sample = segment_images(
        golden_path, sample_path, segmenter=segmenter,
        golden_click=golden_click, sample_click=sample_click, cfg=cfg,
        golden_result=golden_result, sample_result=sample_result,
    )

    if roi_path and os.path.exists(roi_path):
        roi = RoiDefinition.from_json(roi_path)
        print(f"[ROI] 讀取既有 ROI 定義: {roi_path}")
    elif roi_rect is not None:
        h, w = golden.image.shape[:2]
        roi = create_roi_from_rect(golden.contour, roi_rect, (w, h), cfg.resample)
        if roi_path:
            os.makedirs(os.path.dirname(roi_path) or ".", exist_ok=True)
            roi.to_json(roi_path)
            print(f"[ROI] 已建立並儲存至 {roi_path}")
    else:
        print("[ROI] 未提供 ROI 定義，開啟互動式選取視窗...")
        roi = select_roi_interactive(golden.image, golden.contour, cfg.resample)
        if roi_path:
            os.makedirs(os.path.dirname(roi_path) or ".", exist_ok=True)
            roi.to_json(roi_path)

    # --- 對齊 (同時跑 ORB+RANSAC 與 PCA+ICP，自動比較挑選較穩定者) ---
    best_align, all_align = compare_and_align(
        sample.gray, golden.gray, sample.mask, golden.mask,
        sample.contour, golden.contour, cfg.alignment, method=method,
    )
    print(f"[Alignment] 採用方法: {best_align.method}, 殘差: {best_align.residual:.3f}px")
    for k, v in all_align.items():
        status = "OK" if v.success else "FAILED"
        print(f"  - {k}: {status}, residual={v.residual:.3f}, details={v.details}")

    sample_contour_aligned = transform_points(sample.contour, best_align.matrix)

    # --- 缺陷偵測 (幾何比對) + 損耗% (比對結果彙整) ---
    defect = detect_defects(golden.contour, sample_contour_aligned, roi, cfg.defect)
    loss = compute_loss_percent(defect, cfg.evaluation)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    visualize_result(golden.contour, sample_contour_aligned, defect, loss,
                      out_path=out_path, title_prefix=title_prefix)

    summary = {
        "golden_path": golden_path,
        "sample_path": sample_path,
        "alignment_method": best_align.method,
        "alignment_residual_px": best_align.residual,
        "loss_percent": loss.loss_percent,
        "loss_method": loss.method,
        "n_defect_segments": loss.n_defect_segments,
        "total_defect_area_px2": loss.total_defect_area_px2,
        "total_defect_arclength_px": loss.total_defect_arclength_px,
        "roi_arclength_px": loss.roi_arclength_px,
        "visualization": out_path,
    }
    return summary


def parse_point(s: str):
    parts = [float(p) for p in s.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("點擊座標需要 2 個以逗號分隔的數值: x,y")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description="陶瓷刀刃缺角/裂痕影像比對檢測 (SAM2 分割版)")
    parser.add_argument("--golden", required=True, help="標準品影像路徑")
    parser.add_argument("--sample", required=True, help="待測樣品影像路徑")
    parser.add_argument("--segmenter", choices=["sam2", "threshold"], default="sam2",
                         help="分割方式: sam2 (預設，真實照片) / threshold (合成圖或乾淨單色背景)")
    parser.add_argument("--golden-click", type=parse_point, default=None,
                         help="SAM2 分割用: 在標準品影像上點擊物體的座標 x,y")
    parser.add_argument("--sample-click", type=parse_point, default=None,
                         help="SAM2 分割用: 在樣品影像上點擊物體的座標 x,y "
                              "(省略則自動在樣品圖中比對出同一個物體)")
    parser.add_argument("--roi", default=None, help="ROI 定義 json 路徑 (讀取或儲存)")
    parser.add_argument("--roi-rect", type=parse_rect, default=None,
                         help="以 x,y,w,h 直接定義 ROI 矩形 (跳過互動式選取)")
    parser.add_argument("--method", choices=["auto", "orb", "icp"], default="auto",
                         help="對齊方法: auto (比較兩者)/orb/icp")
    parser.add_argument("--out", default="output/result.png", help="視覺化結果輸出路徑")
    args = parser.parse_args()

    summary = run_pipeline(
        args.golden, args.sample, roi_path=args.roi, roi_rect=args.roi_rect,
        method=args.method, out_path=args.out, segmenter=args.segmenter,
        golden_click=args.golden_click, sample_click=args.sample_click,
    )

    print("\n=== 結果摘要 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
