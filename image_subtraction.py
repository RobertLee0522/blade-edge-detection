"""
影像相減缺陷偵測模組
====================

為什麼直接把兩張照片相減不行？
  - 背景完全不同 (白牆 vs 金屬治具、不同紋理)
  - 方位/尺度不同 (刀片有旋轉、不同拍攝距離)
  - 光照不同 (亮度、對比度、陰影位置都不一樣)
  - 部分遮蔽 (治具可能遮住刀片某些部分)

本模組的解決策略 (每個問題對應一個步驟):
  1. 分割   → 用 LAB b* 色彩分割把陶瓷片從背景切乾淨，消除背景差異
  2. 對齊   → 用 PCA+ICP 把樣品刀片對齊到標準品的座標系，消除旋轉/尺度差
  3. 遮罩交集 → 只比較「兩張都確定是刀片區域」的像素，消除遮蔽邊界偽陽性
  4. 邊緣縮邊 → 遮罩往內縮幾像素，排除對齊邊界殘差
  5. 正規化  → CLAHE 局部對比均衡 + 全域亮度校正，消除光照差異
  6. 相減   → 取絕對差值
  7. 自適應門檻 → 用遮罩外圍區域的差值分布估計雜訊，不需人工調參數
  8. 形態後處理 → 開閉運算去雜訊、連通分析找出缺陷區段

用法範例 (不需 SAM2/GPU，只需彩色分割):
    from color_segment import segment_ceramic
    from image_subtraction import subtract_detect, visualize_subtraction_result

    golden = segment_ceramic("golden.jpg")
    sample = segment_ceramic("sample.jpg")
    result = subtract_detect(golden, sample)
    visualize_subtraction_result(golden, sample, result, "output/diff_result.png")
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from main import (
    PreprocessResult, Config, DEFAULT_CONFIG,
    compare_and_align, refine_alignment_excluding_defects,
    transform_points, invert_affine, polygon_signed_area,
)


# =============================================================================
# 配置
# =============================================================================

@dataclass
class ImageSubtractionConfig:
    """影像相減缺陷偵測的所有可調參數，集中於此方便校正。"""

    # --- 正規化 ---
    use_clahe: bool = True          # 是否用 CLAHE 局部均衡化
    clahe_clip: float = 2.0         # CLAHE clipLimit
    clahe_tile: int = 8             # CLAHE tileGridSize

    # --- 自適應門檻 ---
    # 門檻 = max(abs_min, noise_k * 雜訊標準差)
    # 雜訊由「兩張遮罩都確定是刀片且差值在低百分位」的區域估計
    abs_min_threshold: int = 20     # 絕對最低門檻 (0-255)，避免門檻低到不合理
    noise_k: float = 3.5            # 幾倍雜訊標準差 (提高可減少假陽性)

    # --- 形態後處理 ---
    morph_open_px: int = 5          # 開運算核大小，去細碎雜訊點
    morph_close_px: int = 9         # 閉運算核大小，連接相鄰缺陷
    morph_open_iter: int = 1
    morph_close_iter: int = 2

    # --- 遮罩邊緣縮邊 ---
    # 對齊邊界附近的誤差會讓差值偏大，縮邊後排除這些假陽性
    # 實拍照片背景差異大，建議設得比合成圖更大
    mask_erode_px: int = 12

    # --- 缺陷過濾 ---
    min_defect_area_px2: float = 150.0  # 過小連通塊視為雜訊 (平方像素)
    # 缺陷中心距遮罩邊緣多近時警告為「可能邊緣誤差」(像素數，0=不過濾)
    edge_artifact_margin_px: int = 20

    # --- 對齊方法 ---
    align_method: str = "auto"          # "auto" / "orb" / "icp"


DEFAULT_SUBTRACTION_CONFIG = ImageSubtractionConfig()


# =============================================================================
# 結果型別
# =============================================================================

@dataclass
class SubtractionDefect:
    """單一缺陷連通塊的量測結果。"""
    cx: float              # 形心 x (在「標準品座標系」下)
    cy: float              # 形心 y
    area_px2: float        # 面積 (像素²)
    max_diff: float        # 最大差值強度 (0-255)
    mean_diff: float       # 平均差值強度
    bbox: Tuple[int, int, int, int]   # (x, y, w, h)
    edge_artifact: bool = False  # 形心靠近遮罩邊緣，可能是對齊誤差造成的假陽性


@dataclass
class SubtractionResult:
    """影像相減缺陷偵測的完整結果。"""
    # 對齊矩陣：把「樣品」座標系的點變換到「標準品」座標系
    align_matrix: np.ndarray

    # 各個中間結果 (方便除錯視覺化)
    golden_norm: np.ndarray          # 正規化後的標準品灰階 (只含刀片區)
    sample_warped_norm: np.ndarray   # 對齊+正規化後的樣品灰階 (只含刀片區)
    diff_raw: np.ndarray             # 原始絕對差值圖 (全圖尺寸)
    diff_masked: np.ndarray          # 套遮罩後的差值圖
    defect_mask: np.ndarray          # 二值化缺陷遮罩

    # 統計
    noise_sigma: float               # 估計雜訊標準差
    threshold: float                 # 實際使用的門檻值 (0-255)
    roi_area_px2: float              # 比較區域總面積 (遮罩交集)
    defects: List[SubtractionDefect] = field(default_factory=list)

    @property
    def confirmed_defects(self) -> List[SubtractionDefect]:
        """排除邊緣假陽性後的確認缺陷清單。"""
        return [d for d in self.defects if not d.edge_artifact]

    @property
    def total_defect_area_px2(self) -> float:
        """只計「確認缺陷」的面積 (排除邊緣假陽性)。"""
        return float(sum(d.area_px2 for d in self.confirmed_defects))

    @property
    def loss_percent(self) -> float:
        if self.roi_area_px2 < 1.0:
            return 0.0
        return 100.0 * self.total_defect_area_px2 / self.roi_area_px2

    @property
    def n_defects(self) -> int:
        """確認缺陷數量 (排除邊緣假陽性)。"""
        return len(self.confirmed_defects)

    @property
    def n_suspected_edge_artifacts(self) -> int:
        return len([d for d in self.defects if d.edge_artifact])


# =============================================================================
# 核心函式
# =============================================================================

def _normalize_brightness(img: np.ndarray, ref: np.ndarray,
                           mask: np.ndarray) -> np.ndarray:
    """
    把 img 的整體亮度/對比調整到與 ref 相近 (只在 mask 區域內計算統計)。
    消除不同光照條件造成的系統性亮度差。
    """
    m = mask > 0
    if m.sum() < 50:
        return img.copy()
    mu_ref = float(ref[m].mean())
    mu_img = float(img[m].mean())
    shift = mu_ref - mu_img
    out = np.clip(img.astype(np.float32) + shift, 0, 255).astype(np.uint8)
    return out


def _apply_clahe(gray: np.ndarray, cfg: ImageSubtractionConfig) -> np.ndarray:
    """CLAHE 局部對比均衡，消除不同光照方向造成的明暗梯度差異。"""
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip,
        tileGridSize=(cfg.clahe_tile, cfg.clahe_tile),
    )
    return clahe.apply(gray)


def _estimate_noise_sigma(diff: np.ndarray, mask: np.ndarray) -> float:
    """
    估計「對齊後正常區域相減」的背景雜訊標準差。

    核心假設: 刀片大部分區域是正常的，缺陷只佔少數。
    因此差值分布「下 25% 分位」以下的像素幾乎都是正常背景，
    用這些像素的標準差估計雜訊，缺陷的高差值不會拉高估計值。

    為何不用 MAD (中位數絕對偏差):
      若缺陷區面積超過 15-20% 且差值很大，MAD 會被高差值拖高，
      導致門檻過高而漏掉真正的缺陷。
    """
    vals = diff[mask > 0].astype(np.float32)
    if len(vals) < 10:
        return 0.0
    # 只用差值最小的 25% 來估計正常背景的雜訊分布
    q25 = float(np.percentile(vals, 25))
    noise_vals = vals[vals <= q25]
    if len(noise_vals) < 5:
        return float(np.std(vals))
    return float(np.std(noise_vals))


def _distance_from_mask_edge(mask: np.ndarray) -> np.ndarray:
    """計算每個遮罩內像素距「遮罩邊緣」的距離 (用 distanceTransform)。"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return dist


def subtract_detect(golden: PreprocessResult,
                    sample: PreprocessResult,
                    cfg: ImageSubtractionConfig = None,
                    align_cfg=None) -> SubtractionResult:
    """
    主函式: 對齊 → 遮罩交集 → 正規化 → 相減 → 缺陷分析。

    golden: 標準品的分割結果 (PreprocessResult)
    sample: 待測樣品的分割結果
    cfg   : 影像相減的參數 (None 則用預設值)
    align_cfg: 對齊的參數 (None 則用 DEFAULT_CONFIG.alignment)

    回傳 SubtractionResult。
    """
    cfg = cfg or DEFAULT_SUBTRACTION_CONFIG
    align_cfg = align_cfg or DEFAULT_CONFIG.alignment

    # ------------------------------------------------------------------
    # 步驟 1: 對齊 — 把樣品轉換到標準品座標系
    # ------------------------------------------------------------------
    best_align, _ = compare_and_align(
        sample.gray, golden.gray,
        sample.mask, golden.mask,
        sample.contour, golden.contour,
        align_cfg, method=cfg.align_method,
    )
    refined_M, refined_res = refine_alignment_excluding_defects(
        sample.contour, golden.contour, best_align.matrix, align_cfg)
    align_matrix = refined_M if refined_res < best_align.residual else best_align.matrix

    # ------------------------------------------------------------------
    # 步驟 2: 把樣品影像 (灰階+遮罩) warp 到標準品座標系
    # ------------------------------------------------------------------
    H, W = golden.gray.shape[:2]

    sample_gray_warped = cv2.warpAffine(
        sample.gray, align_matrix, (W, H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    sample_mask_warped = cv2.warpAffine(
        sample.mask, align_matrix, (W, H),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # ------------------------------------------------------------------
    # 步驟 3: 遮罩交集 + 縮邊
    # 只比較「兩張都確認是刀片」的像素；縮邊排除邊緣對齊誤差
    # ------------------------------------------------------------------
    intersection_mask = cv2.bitwise_and(
        (golden.mask > 0).astype(np.uint8) * 255,
        (sample_mask_warped > 0).astype(np.uint8) * 255,
    )
    if cfg.mask_erode_px > 0:
        ek = cfg.mask_erode_px * 2 + 1
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek))
        intersection_mask = cv2.erode(intersection_mask, erode_kernel, iterations=1)

    roi_area = float(np.count_nonzero(intersection_mask))

    # ------------------------------------------------------------------
    # 步驟 4: 正規化 — 先全域亮度校正，再 CLAHE 局部對比均衡
    # ------------------------------------------------------------------
    golden_gray = golden.gray.copy()
    sample_gray_aligned = _normalize_brightness(
        sample_gray_warped, golden_gray, intersection_mask)

    if cfg.use_clahe:
        golden_norm = _apply_clahe(golden_gray, cfg)
        sample_norm = _apply_clahe(sample_gray_aligned, cfg)
    else:
        golden_norm = golden_gray
        sample_norm = sample_gray_aligned

    # 把 CLAHE 結果再做一次全域亮度對齊 (CLAHE 可能拉開兩者的亮度差距)
    sample_norm = _normalize_brightness(sample_norm, golden_norm, intersection_mask)

    # ------------------------------------------------------------------
    # 步驟 5: 相減 (絕對差值)
    # ------------------------------------------------------------------
    diff_raw = cv2.absdiff(golden_norm, sample_norm)

    diff_masked = np.where(intersection_mask > 0, diff_raw, 0).astype(np.uint8)

    # ------------------------------------------------------------------
    # 步驟 6: 自適應門檻
    # 雜訊標準差 → 不需要人工設定固定數字
    # ------------------------------------------------------------------
    noise_sigma = _estimate_noise_sigma(diff_masked, intersection_mask)
    threshold = max(float(cfg.abs_min_threshold), cfg.noise_k * noise_sigma)

    _, binary = cv2.threshold(diff_masked, threshold, 255, cv2.THRESH_BINARY)

    # ------------------------------------------------------------------
    # 步驟 7: 形態後處理 — 去細碎雜訊，合併相鄰缺陷
    # ------------------------------------------------------------------
    open_k = cfg.morph_open_px * 2 + 1
    close_k = cfg.morph_close_px * 2 + 1
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

    defect_mask = binary.copy()
    if cfg.morph_open_iter > 0:
        defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_OPEN,
                                        open_kernel, iterations=cfg.morph_open_iter)
    if cfg.morph_close_iter > 0:
        defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_CLOSE,
                                        close_kernel, iterations=cfg.morph_close_iter)

    # ------------------------------------------------------------------
    # 步驟 8: 連通分析 — 找出各缺陷區塊的位置和大小
    # ------------------------------------------------------------------
    # 先計算遮罩內各點距邊緣的距離，用來標記可能的對齊邊緣假陽性
    edge_dist_map = _distance_from_mask_edge(intersection_mask)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        defect_mask, connectivity=8)

    defects: List[SubtractionDefect] = []
    for i in range(1, n_labels):   # 跳過 label=0 (背景)
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_defect_area_px2:
            continue
        region_mask = (labels == i)
        diff_vals = diff_masked[region_mask].astype(np.float32)
        cx = float(centroids[i, 0])
        cy = float(centroids[i, 1])

        # 邊緣假陽性判斷: 若缺陷形心落在遮罩邊緣附近，標記為可疑
        cxi, cyi = int(np.clip(cx, 0, W-1)), int(np.clip(cy, 0, H-1))
        dist_at_centroid = float(edge_dist_map[cyi, cxi])
        is_edge_artifact = (cfg.edge_artifact_margin_px > 0 and
                            dist_at_centroid < cfg.edge_artifact_margin_px)

        defects.append(SubtractionDefect(
            cx=cx,
            cy=cy,
            area_px2=area,
            max_diff=float(diff_vals.max()),
            mean_diff=float(diff_vals.mean()),
            bbox=(
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_HEIGHT]),
            ),
            edge_artifact=is_edge_artifact,
        ))

    # 依面積排序 (最大的缺陷優先)；把確認的邊緣假陽性排到最後
    defects.sort(key=lambda d: (d.edge_artifact, -d.area_px2))

    return SubtractionResult(
        align_matrix=align_matrix,
        golden_norm=golden_norm,
        sample_warped_norm=sample_norm,
        diff_raw=diff_raw,
        diff_masked=diff_masked,
        defect_mask=defect_mask,
        noise_sigma=noise_sigma,
        threshold=threshold,
        roi_area_px2=roi_area,
        defects=defects,
    )


# =============================================================================
# 視覺化
# =============================================================================

def _draw_label(img: np.ndarray, text: str, org, scale: float,
                color, thick: int):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + bl + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def build_diff_heatmap(diff_masked: np.ndarray,
                        defect_mask: np.ndarray,
                        threshold: float) -> np.ndarray:
    """
    建立差值熱圖:
      - 灰色底   = 對齊後刀片的公共區域 (差值低，正常)
      - 暖色漸層 = 差值大的區域 (可能缺陷)
      - 紅框/輪廓 = 超過門檻、確認為缺陷的區域
    """
    # 把差值映射成彩色 (COLORMAP_JET: 藍低→紅高)
    diff_vis = np.clip(diff_masked.astype(np.float32) / 255.0 * 3, 0, 1)
    diff_8u = (diff_vis * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(diff_8u, cv2.COLORMAP_JET)

    # 遮住非刀片區域 (改成深灰)
    no_blade = diff_masked == 0
    heatmap[no_blade] = [30, 30, 30]

    # 把缺陷邊界用亮白框標出
    contours, _ = cv2.findContours(defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(heatmap, contours, -1, (255, 255, 255), 2)

    return heatmap


def visualize_subtraction_result(golden: PreprocessResult,
                                  sample: PreprocessResult,
                                  result: SubtractionResult,
                                  out_path: str = "output/diff_result.png",
                                  title: str = "") -> str:
    """
    產生四宮格結果圖，直接在樣品原圖上標注缺陷位置。

    四格佈局:
      左上: 標準品 (綠色輪廓)
      右上: 樣品 (以對齊矩陣反算，把標準品輪廓疊在樣品原圖上)
      左下: 差值熱圖 (顏色代表差距大小)
      右下: 缺陷遮罩 + 統計數字
    """
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    H, W = golden.image.shape[:2]
    s = float(np.clip(W / 1200.0, 0.4, 2.5))

    # --- 面板 1: 標準品 ---
    panel_golden = golden.image.copy()
    cv2.drawContours(panel_golden,
                     [golden.contour.reshape(-1, 1, 2).astype(np.int32)],
                     -1, (0, 220, 0), max(1, int(2 * s)), cv2.LINE_AA)
    _draw_label(panel_golden, "Golden (reference)", (int(10*s), int(40*s)),
                0.8*s, (0, 220, 0), max(1, int(2*s)))

    # --- 面板 2: 樣品 (把標準品輪廓投影過去) ---
    inv = invert_affine(result.align_matrix)
    panel_sample = sample.image.copy()
    g_in_sample = transform_points(
        golden.contour.astype(np.float64), inv).astype(np.int32)
    cv2.polylines(panel_sample, [g_in_sample.reshape(-1, 1, 2)], True,
                  (0, 220, 0), max(1, int(2*s)), cv2.LINE_AA)
    cv2.drawContours(panel_sample, [sample.contour_raw], -1,
                     (60, 60, 255), max(1, int(2*s)), cv2.LINE_AA)
    _draw_label(panel_sample, "Sample (blue=actual  green=expected)",
                (int(10*s), int(40*s)), 0.8*s, (255, 255, 255), max(1, int(2*s)))

    # --- 面板 3: 差值熱圖 ---
    panel_diff = build_diff_heatmap(result.diff_masked, result.defect_mask, result.threshold)
    panel_diff_bgr = cv2.cvtColor(
        cv2.cvtColor(panel_diff, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    panel_diff_bgr = panel_diff   # 保持彩色

    thr_str = f"thr={result.threshold:.0f}  noise={result.noise_sigma:.1f}"
    _draw_label(panel_diff_bgr, f"Diff heatmap  {thr_str}",
                (int(10*s), int(40*s)), 0.8*s, (255, 255, 255), max(1, int(2*s)))

    # --- 面板 4: 缺陷摘要 (疊在樣品原圖) ---
    verdict = "NG" if result.defects else "OK"
    vcol = (0, 0, 255) if result.defects else (0, 200, 0)
    panel_verdict = sample.image.copy()

    confirmed = result.confirmed_defects
    suspected = [d for d in result.defects if d.edge_artifact]
    all_defects_sorted = confirmed + suspected   # 確認的先畫

    for i, d in enumerate(confirmed, 1):
        # 把缺陷中心點從「標準品座標系」反算回「樣品座標系」標注
        pt_in_golden = np.array([[d.cx, d.cy]], dtype=np.float64)
        pt_in_sample = transform_points(pt_in_golden, inv)[0]
        cx_s, cy_s = int(pt_in_sample[0]), int(pt_in_sample[1])

        r = int(max(np.sqrt(d.area_px2 / np.pi) * 1.5, 20 * s))
        cv2.circle(panel_verdict, (cx_s, cy_s), r, (0, 0, 255),
                   max(2, int(3*s)), cv2.LINE_AA)
        _draw_label(panel_verdict, f"#{i}  {d.area_px2:.0f}px²",
                    (cx_s + r + int(6*s), cy_s), 0.8*s,
                    (0, 0, 255), max(1, int(2*s)))

    for d in suspected:
        # 邊緣假陽性用橘色虛線圓表示
        pt_in_golden = np.array([[d.cx, d.cy]], dtype=np.float64)
        pt_in_sample = transform_points(pt_in_golden, inv)[0]
        cx_s, cy_s = int(pt_in_sample[0]), int(pt_in_sample[1])
        r = int(max(np.sqrt(d.area_px2 / np.pi) * 1.5, 20 * s))
        cv2.circle(panel_verdict, (cx_s, cy_s), r, (0, 140, 255),
                   max(1, int(2*s)), cv2.LINE_AA)

    y = int(40*s)
    _draw_label(panel_verdict, f"{title}{verdict}  Loss={result.loss_percent:.2f}%",
                (int(10*s), y), 1.2*s, vcol, max(2, int(3*s)))
    for line in (
        f"confirmed defects : {result.n_defects}  (red circles)",
        f"edge artifacts    : {result.n_suspected_edge_artifacts}  (orange, excluded)",
        f"defect area : {result.total_defect_area_px2:.0f} px²",
        f"roi area    : {result.roi_area_px2:.0f} px²",
        f"threshold   : {result.threshold:.0f}  noise σ={result.noise_sigma:.1f}",
    ):
        y += int(38*s)
        _draw_label(panel_verdict, line, (int(10*s), y), 0.75*s,
                    (255, 255, 255), max(1, int(2*s)))

    # --- 組合四格 ---
    top = np.hstack([panel_golden, panel_sample])
    bot = np.hstack([panel_diff_bgr, panel_verdict])

    # 若高度不同則補齊
    th, bh = top.shape[0], bot.shape[0]
    if th != bh:
        pad = abs(th - bh)
        bar = np.zeros((pad, top.shape[1], 3), np.uint8)
        if th < bh:
            top = np.vstack([top, bar])
        else:
            bot = np.vstack([bot, bar])

    combined = np.vstack([top, bot])
    cv2.imwrite(out_path, combined)
    return out_path


# =============================================================================
# 獨立執行 / CLI
# =============================================================================

def main():
    import argparse, json

    parser = argparse.ArgumentParser(
        description="影像相減缺陷偵測 (對齊→交集遮罩→正規化→相減)")
    parser.add_argument("--golden", required=True, help="標準品影像路徑")
    parser.add_argument("--sample", required=True, help="待測樣品影像路徑")
    parser.add_argument("--segmenter",
                        choices=["color", "threshold"],
                        default="color",
                        help="分割方式: color (彩色LAB，預設) / threshold (灰階閾值)")
    parser.add_argument("--scale", type=float, default=0.25,
                        help="影像縮放比例 (color 分割預設 0.25)")
    parser.add_argument("--out", default="output/diff_result.png",
                        help="結果圖輸出路徑")
    parser.add_argument("--min-threshold", type=int, default=15,
                        help="差值絕對最低門檻 (0-255，預設 15)")
    parser.add_argument("--noise-k", type=float, default=3.0,
                        help="雜訊門檻倍率 (預設 3.0)")
    parser.add_argument("--erode-px", type=int, default=8,
                        help="遮罩縮邊像素數 (預設 8)")
    args = parser.parse_args()

    # 分割
    if args.segmenter == "color":
        from color_segment import segment_ceramic
        print(f"[Segment] 彩色分割 (scale={args.scale})...")
        golden = segment_ceramic(args.golden, scale=args.scale)
        sample = segment_ceramic(args.sample, scale=args.scale)
    else:
        from main import extract_contour
        print("[Segment] 灰階閾值分割...")
        golden = extract_contour(args.golden)
        sample = extract_contour(args.sample)

    print(f"[Segment] golden 輪廓點數={len(golden.contour)}, "
          f"sample 輪廓點數={len(sample.contour)}")

    # 設定參數
    cfg = ImageSubtractionConfig(
        abs_min_threshold=args.min_threshold,
        noise_k=args.noise_k,
        mask_erode_px=args.erode_px,
    )

    # 執行
    print("[Subtract] 對齊 + 相減缺陷偵測中...")
    result = subtract_detect(golden, sample, cfg=cfg)

    print(f"[Result] 雜訊σ={result.noise_sigma:.2f}  門檻={result.threshold:.2f}")
    print(f"[Result] 確認缺陷 {result.n_defects} 個  "
          f"損耗率={result.loss_percent:.2f}%  "
          f"缺陷面積={result.total_defect_area_px2:.0f}px²")
    if result.n_suspected_edge_artifacts > 0:
        print(f"[Result] 邊緣假陽性 (已排除): {result.n_suspected_edge_artifacts} 個")
    for i, d in enumerate(result.confirmed_defects, 1):
        print(f"  確認缺陷#{i}: 面積={d.area_px2:.0f}px²  "
              f"最大差值={d.max_diff:.0f}  形心=({d.cx:.0f},{d.cy:.0f})")
    for j, d in enumerate(result.defects, 1):
        if d.edge_artifact:
            print(f"  邊緣假陽性#{j}: 面積={d.area_px2:.0f}px²  形心=({d.cx:.0f},{d.cy:.0f})")

    out = visualize_subtraction_result(golden, sample, result, args.out)
    print(f"[Output] 結果圖已儲存至 {out}")

    summary = {
        "golden": args.golden,
        "sample": args.sample,
        "verdict": "NG" if result.n_defects > 0 else "OK",
        "n_confirmed_defects": result.n_defects,
        "n_edge_artifacts_excluded": result.n_suspected_edge_artifacts,
        "loss_percent": result.loss_percent,
        "total_defect_area_px2": result.total_defect_area_px2,
        "roi_area_px2": result.roi_area_px2,
        "threshold": result.threshold,
        "noise_sigma": result.noise_sigma,
        "output": out,
    }
    print("\n=== 結果摘要 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
