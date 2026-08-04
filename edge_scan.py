"""
刃口外觀掃描 —— 抓「輪廓沒變、但表面有裂痕/崩損」的缺陷。

為什麼需要這個模組
------------------
遮罩相減 (main.detect_defects_by_mask_diff) 比的是「外形少了多少料」。
它抓得到缺角，但對這兩種缺陷是原理上盲目的:

  * 表面裂痕 —— 陶瓷裂了但沒掉料，外形輪廓一模一樣
  * 刃口崩損/暗損 —— 只吃掉幾個 px 深，遠小於對位容差就被當雜訊

實測 S__119775292_0.jpg 就是這種: 沿 ROI 那段刃口的輪廓偏差幾乎是 0
(遮罩相減判 OK)，但照片上明顯有暗色裂痕與刃口崩損。

做法
----
把 ROI 那段弧線「展開」成一條直的帶狀影像 (arc_length x depth):

    對弧線上每一點，沿內法線往刀片內部取樣 IN0..IN1 px
    -> band[i, d] = 弧長位置 i、離刃口 d px 處的像素

在這個座標系裡，正常的刃口沿弧長是自相似的 —— 每個深度 d 的亮度應該
沿弧長大致固定。裂痕與崩損就是局部「比同深度的正常值暗一截」的地方。

用「同深度的沿弧長中位數」當基準有三個好處:
  1. 刃口本來就有的陰影 (每片都有) 會進基準，不會被當缺陷
  2. 不需要跟標準品比亮度 —— 標準品放白墊、樣品放金屬治具也沒差
  3. 缺陷是局部的 (通常 <20% 弧長)，中位數不會被它汙染

有效區遮罩很重要: 刀片在尖端會變窄，往內取樣 40+px 會直接穿出另一側
取到背景，那些位置必須排除，否則背景的明暗會把統計基準整個帶歪
(實測未排除時標準品的「正常起伏」被灌到 41 L，門檻高到什麼都測不到)。


現況 —— 請先讀這段
------------------
在 S__119955465_0 (標準品) vs S__119775292_0 (缺陷品) 這組上可以正確
抓到使用者指認的那道刃口裂紋:

    偵測到 1 塊: 弧 486-498、深 2-7px、面積 51px^2、峰值 38.1 L (2.4x)
    標準品自比: 0 個誤報

那個位置換算回原始照片是 (1239, 492)，與使用者另外拍的裂紋放大圖
(test_data/defeact0.jpg) 是同一處。這是遮罩相減完全看不到的缺陷 ——
該處的外形輪廓與標準品幾乎完全吻合。

一開始這個做法是失敗的 (只抓到右尖端的假影、漏掉真裂紋)，靠三件事修好，
每一件都是必要的:

  1. **丟掉 ROI 兩端** (arc_margin_px)。端點的法線算不準、取樣帶又會壓到
     治具，實測右尖端旁的金屬治具造成 31.2 的假峰值，僅次於真缺陷的 38.0。
  2. **沿弧長方向的形態學閉運算** (streak_close_px) 壓掉輪廓重取樣造成的
     1-2px 垂直細紋。細紋原本強度蓋過真缺陷。注意不能用高斯模糊代替 ——
     那會同時削弱缺陷，實測分離倍率反而從 1.29 掉到 1.07。
  3. **依峰值暗度而非面積排序**。治具假影的面積常比真裂紋大 (70 vs 60 px^2)
     但暗度低得多 (1.3x vs 2.4x)，用面積排會把假影排到第一個。


限制
----
**門檻是在單一組樣本上校準的**，還沒有在更多刀片上驗證過。threshold_k
現在是 1.5 x 標準品最暗的正常特徵，這個值剛好能把真裂紋 (2.4x) 留下、
把治具假影 (1.3x) 濾掉 —— 兩者之間的裕度並不大。換一批照片
(不同光線、不同治具、不同刀型) 之前，請先用已知good/NG的樣本確認一次。

判 OK 時不要直接相信「沒有缺陷」: 先看 edgescan.png 的展開圖，
真缺陷在那張圖上肉眼很明顯，比任何門檻都可靠。

要讓它變成真正的偵測器，需要的是比「暗度」更有辨識力的特徵，例如:
  * 方向性 —— 裂痕是細長的線狀結構，倒角陰影是沿弧長連續的帶狀
  * 頻譜/紋理 —— 崩損處的表面粗糙度與完好處不同
  * 深度剖面形狀 —— 正常刃口的亮度沿深度是單調的，崩損會破壞這個形狀
在那之前，請把 render_edge_scan() 的輸出當作人工複判的工具。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class EdgeScanConfig:
    # 取樣帶: 從刃口往刀片內部 IN0..IN1 px。IN0 從 2 開始，跳過輪廓本身
    # 那一兩個 px 的分割抖動。IN1 要涵蓋整個刃面又不要深到刀片中央。
    #
    # 這兩個值是在「特徵尺寸 272px 的工件」(golden_profiles/default，
    # 0.25 倍工作解析度) 上校準的。標準品檔各自的解析度不一定相同 ——
    # 全解析度建檔的工件特徵尺寸可能到 1147px，同樣的 44px 取樣帶只會
    # 掃到刃面 1/4 的深度，裂紋根本進不了統計。所以預設會依實際工件
    # 大小自動換算 (見 auto_depth)。
    depth_from_px: int = 2
    depth_to_px: int = 46
    # 校準時的工件特徵尺寸 = sqrt(遮罩面積)。default 的遮罩 74094px^2 -> 272
    ref_part_size_px: float = 272.0
    # True = 依 sqrt(標準品遮罩面積) / ref_part_size_px 自動縮放取樣深度與
    # 面積下限。關掉的話上面兩個值就照字面使用 (只有在你確定所有標準品檔
    # 都用同一個工作解析度時才該關)。
    auto_depth: bool = True
    # 沿弧長的照明壓平尺度。要遠大於缺陷長度，否則缺陷會被自己的平均值抵消掉
    illum_sigma_px: float = 120.0
    # ROI 兩端要丟掉幾個點。端點的法線沒有完整鄰居可算、取樣帶又常常跨出
    # 物體或壓到治具，實測兩端是最大的誤報來源 (右尖端旁的金屬治具在
    # 弧 800-850 造成 31.2 的假峰值，僅次於真缺陷的 38.0)。
    arc_margin_px: int = 40
    # 沿弧長方向的細紋抑制。輪廓重取樣會在展開圖上留下 1-2px 寬的垂直
    # 條紋，強度足以蓋過真缺陷。用「沿弧長的形態學閉運算」壓掉:
    # 細紋在弧長方向只有 1-2px 會被填平，缺陷有上百 px 不受影響。
    # 注意不能改用高斯模糊 —— 那會同時削弱缺陷 (實測分離倍率反而更差)。
    streak_close_px: int = 9
    # 判定門檻 = threshold_k x (標準品刃口最暗的正常特徵)。
    # 標準品依定義是無缺陷的，所以「比標準品最暗處還暗」才有資格算異常。
    # 1.5 這個值把真裂紋 (實測 2.4x) 留下、治具假影 (1.3x) 濾掉，
    # 但兩者的裕度不大且只在單一組樣本上校準過 —— 見模組開頭「限制」。
    threshold_k: float = 1.5
    # 門檻的絕對下限 (L 通道刻度)。標準品拍得極乾淨時統計量會退化到 0，
    # 沒有下限的話門檻變成 0，整條帶都會變成缺陷
    min_threshold_L: float = 10.0
    # 面積下限，濾掉單點雜訊 (單位: 展開圖上的 px^2)。
    # 實測真缺陷在展開圖上只有 ~60px^2 (刃口崩損通常又細又長)，
    # 設 80 會直接把它濾掉，所以放寬到 40。
    min_area_px2: int = 40
    # 相鄰異常區在弧長方向靠這麼近就併成同一塊 (裂痕常常斷斷續續)
    merge_gap_px: int = 12


@dataclass
class EdgeAnomaly:
    """一塊刃口異常。位置以「沿 ROI 弧長的索引區間」表示。"""
    arc_from: int              # 起點 (ROI 弧線上的索引)
    arc_to: int
    depth_from_px: float       # 離刃口多深
    depth_to_px: float
    area_px2: float
    peak_darkness: float       # 峰值比正常暗多少 (L 刻度)
    peak_k: float              # 峰值是正常起伏的幾倍
    centroid_xy: tuple         # 標準品座標系的位置
    contour: np.ndarray        # 標準品座標系的外框，可直接畫回照片上


@dataclass
class EdgeScanResult:
    band_golden: Optional[np.ndarray]   # 展開的標準品刃口帶 (BGR)
    band_sample: np.ndarray             # 展開的樣品刃口帶 (BGR)
    valid: np.ndarray                   # 有效區 (bool，False = 取樣穿出刀片外)
    darkness: np.ndarray                # 比同深度正常值暗多少 (float, L 刻度)
    anomalies: List[EdgeAnomaly]
    threshold_L: float
    noise_L: float                      # 標準品的正常紋理起伏
    arc_xy: np.ndarray                  # ROI 弧線座標 (標準品座標系)
    normals: np.ndarray                 # 每點的內法線
    cfg: EdgeScanConfig

    @property
    def n_anomalies(self) -> int:
        return len(self.anomalies)

    @property
    def total_area_px2(self) -> float:
        return float(sum(a.area_px2 for a in self.anomalies))


# =============================================================================
# 展開
# =============================================================================

def arc_normals(arc: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """弧線每一點的單位內法線 (指向刀片內部)。"""
    t = np.gradient(arc.astype(np.float64), axis=0)
    t /= (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)

    h, w = mask.shape[:2]
    p = (arc + 4.0 * n).round().astype(int)
    p[:, 0] = np.clip(p[:, 0], 0, w - 1)
    p[:, 1] = np.clip(p[:, 1], 0, h - 1)
    # 多數點落在遮罩內就代表法線指向內部，否則整批翻面
    if (mask[p[:, 1], p[:, 0]] > 0).mean() < 0.5:
        n = -n
    return n


def _sample_grid(arc: np.ndarray, normals: np.ndarray, cfg: EdgeScanConfig):
    off = np.arange(cfg.depth_from_px, cfg.depth_to_px, dtype=np.float32)
    mx = (arc[:, 0:1] + normals[:, 0:1] * off).astype(np.float32)
    my = (arc[:, 1:2] + normals[:, 1:2] * off).astype(np.float32)
    return mx, my


def unroll(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """沿弧線展開成 (弧長 x 深度) 的帶狀影像。"""
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# =============================================================================
# 異常量測
# =============================================================================

def _masked_blur_along_arc(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """只沿弧長方向做加權模糊，無效區不參與 (否則背景會滲進來)。"""
    k = max(3, int(sigma * 4) | 1)
    v = valid.astype(np.float32)
    num = cv2.GaussianBlur(x * v, (1, k), 0, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(v, (1, k), 0, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return num / np.maximum(den, 1e-6)


def _darkness_field(band: np.ndarray, valid: np.ndarray,
                     cfg: EdgeScanConfig) -> np.ndarray:
    """
    每個位置「比同深度的正常刃口暗多少」(L 刻度，只留暗的一側)。

    兩段式:
      1. 沿弧長壓平照明 —— 拍照的光線一頭亮一頭暗是常態，不壓平會整段誤判
      2. 減掉同深度的沿弧長中位數 —— 刃口本身的陰影梯度 (每片都有) 進基準
    """
    L = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    if cfg.streak_close_px > 1:
        # 沿弧長閉運算: 填掉重取樣造成的 1-2px 垂直細紋，不動上百 px 的缺陷
        L = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, cfg.streak_close_px)))
    flat = L - _masked_blur_along_arc(L, valid, cfg.illum_sigma_px)

    # 同深度 (同一 column) 的中位數當基準，只統計有效區
    ref = np.zeros(flat.shape[1], np.float32)
    for d in range(flat.shape[1]):
        col = flat[:, d][valid[:, d]]
        ref[d] = np.median(col) if col.size else 0.0

    dark = np.clip(ref[None, :] - flat, 0.0, None)
    dark[~valid] = 0.0
    return dark


def _noise_level(dark: np.ndarray, valid: np.ndarray, cfg: EdgeScanConfig) -> float:
    """
    「正常刃口最暗能到多暗」。

    用 p99.9 而不是 MAD 或 p99: 標準品拍得乾淨時 MAD 會退化成 0 (實測真的
    是 0.000)，門檻就跟著歸零、整條帶都變缺陷。而 p99 又會把標準品自己的
    倒角陰影當成雜訊切掉，門檻反而偏低。取接近最大值、再由 threshold_k
    加裕度，語意才對得上「比無缺陷的標準品還暗才算異常」。
    """
    v = dark[valid]
    if v.size == 0:
        return cfg.min_threshold_L
    return float(max(np.percentile(v, 99.9), 1.0))


def _merge_and_extract(hot: np.ndarray, dark: np.ndarray, arc: np.ndarray,
                        normals: np.ndarray, cfg: EdgeScanConfig) -> List[EdgeAnomaly]:
    # 裂痕常常斷斷續續，沿弧長把靠得近的接起來再取連通區
    if cfg.merge_gap_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * cfg.merge_gap_px + 1))
        hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, k)
    # 這裡刻意不做開運算: 刃口崩損又細又長，3x3 開運算會把它削掉一半
    # (實測 141px -> 76px)，濾雜訊交給下面的面積門檻就夠了。

    n_lab, lab, st, cen = cv2.connectedComponentsWithStats(hot, 8)
    d0 = cfg.depth_from_px
    out = []
    for i in range(1, n_lab):
        area = float(st[i, cv2.CC_STAT_AREA])
        if area < cfg.min_area_px2:
            continue
        a0 = int(st[i, cv2.CC_STAT_TOP])
        ah = int(st[i, cv2.CC_STAT_HEIGHT])
        dd0 = int(st[i, cv2.CC_STAT_LEFT])
        ddw = int(st[i, cv2.CC_STAT_WIDTH])
        sel = lab == i
        peak = float(dark[sel].max())

        # 展開座標 (弧長 i, 深度 d) -> 標準品影像座標
        ys, xs = np.nonzero(sel)
        pts = arc[ys] + normals[ys] * (xs + d0)[:, None]
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        hull = cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2))

        out.append(EdgeAnomaly(
            arc_from=a0, arc_to=a0 + ah,
            depth_from_px=float(dd0 + d0), depth_to_px=float(dd0 + ddw + d0),
            area_px2=area, peak_darkness=peak, peak_k=0.0,
            centroid_xy=(cx, cy), contour=hull.reshape(-1, 2).astype(np.float64),
        ))
    # 依嚴重度 (峰值暗度) 排序，不是面積 —— 治具假影常常面積比真缺陷大，
    # 但暗得沒那麼明顯，用面積排會把假影排到第一個。
    out.sort(key=lambda a: -a.peak_darkness)
    return out


def scan_edge(sample_image: np.ndarray, sample_mask: np.ndarray,
               arc: np.ndarray, golden_image: np.ndarray = None,
               golden_mask: np.ndarray = None,
               cfg: EdgeScanConfig = None) -> EdgeScanResult:
    """
    沿 ROI 弧線掃描刃口外觀，回報裂痕/崩損。

    sample_image / sample_mask: 已對齊到標準品座標系的樣品影像與遮罩
    arc:                        ROI 弧線 (標準品座標系)
    golden_image / golden_mask: 給了就用標準品的紋理起伏當雜訊基準
                                (沒給就用樣品自己的，較保守)
    """
    cfg = cfg or EdgeScanConfig()
    ref_mask = golden_mask if golden_mask is not None else sample_mask

    # 取樣深度跟著工件實際大小走 —— 各組標準品檔的工作解析度未必相同，
    # 用絕對像素會讓高解析度那幾組只掃到刃面很淺的一層 (見 EdgeScanConfig)
    if cfg.auto_depth:
        part = float(np.sqrt(max(np.count_nonzero(ref_mask), 1)))
        k = part / max(cfg.ref_part_size_px, 1e-6)
        cfg = replace(
            cfg,
            depth_from_px=max(1, int(round(cfg.depth_from_px * k))),
            depth_to_px=max(int(round(cfg.depth_from_px * k)) + 8,
                            int(round(cfg.depth_to_px * k))),
            # 展開圖只有深度軸跟著縮放 (弧長軸是等分索引，與解析度無關)，
            # 所以面積下限是線性而不是平方關係
            min_area_px2=max(8, int(round(cfg.min_area_px2 * k))),
            auto_depth=False,
        )
    normals = arc_normals(arc, ref_mask)
    mx, my = _sample_grid(arc, normals, cfg)

    band_s = unroll(sample_image, mx, my)
    # 有效區: 兩張的遮罩都要有料 —— 尖端往內取樣會穿出刀片，那些位置的
    # 背景明暗會把統計基準帶歪，必須排除
    valid = unroll(sample_mask, mx, my) > 127
    if golden_mask is not None:
        valid &= unroll(golden_mask, mx, my) > 127
    # 邊界那一圈的取樣有一半落在物體外，本來就不可信
    valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # ROI 兩端丟掉 —— 見 EdgeScanConfig.arc_margin_px
    m = int(cfg.arc_margin_px)
    if m > 0 and 2 * m < valid.shape[0]:
        valid[:m] = False
        valid[-m:] = False

    dark_s = _darkness_field(band_s, valid, cfg)

    band_g = None
    if golden_image is not None:
        band_g = unroll(golden_image, mx, my)
        dark_g = _darkness_field(band_g, valid, cfg)
        noise = _noise_level(dark_g, valid, cfg)
    else:
        noise = _noise_level(dark_s, valid, cfg)

    thr = max(cfg.threshold_k * noise, cfg.min_threshold_L)
    hot = ((dark_s > thr) & valid).astype(np.uint8)
    anomalies = _merge_and_extract(hot, dark_s, arc, normals, cfg)
    for a in anomalies:
        a.peak_k = float(a.peak_darkness / max(noise, 1e-6))

    return EdgeScanResult(
        band_golden=band_g, band_sample=band_s, valid=valid, darkness=dark_s,
        anomalies=anomalies, threshold_L=float(thr), noise_L=float(noise),
        arc_xy=arc, normals=normals, cfg=cfg,
    )


# =============================================================================
# 視覺化
# =============================================================================

def _strip(img: np.ndarray, label: str, color, zoom: float = 3.0) -> np.ndarray:
    """展開帶是 (弧長 x 深度)，轉成橫躺並放大才看得清楚。"""
    v = img.transpose(1, 0, 2) if img.ndim == 3 else cv2.cvtColor(img.T, cv2.COLOR_GRAY2BGR)
    v = cv2.resize(v, None, fx=1.0, fy=zoom, interpolation=cv2.INTER_CUBIC)
    from main import _draw_label
    _draw_label(v, label, (10, 20), 0.5, color, 1)
    return v


def render_edge_scan(r: EdgeScanResult) -> np.ndarray:
    """
    把刃口展開圖、異常熱圖與偵測結果疊成一張直觀的圖。

    由上而下: 標準品刃口 / 樣品刃口 / TURBO 異常熱圖 / 樣品+框出的異常。
    橫軸是沿 ROI 的弧長，縱軸是離刃口的深度。
    """
    vmax = max(r.threshold_L * 2.0, float(r.darkness.max()), 1.0)
    heat = cv2.applyColorMap(
        (np.clip(r.darkness / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat[~r.valid] = (40, 40, 40)

    boxed = r.band_sample.copy()
    for i, a in enumerate(r.anomalies, 1):
        cv2.rectangle(boxed, (int(a.depth_from_px - r.cfg.depth_from_px), a.arc_from),
                       (int(a.depth_to_px - r.cfg.depth_from_px), a.arc_to), (0, 0, 255), 1)

    rows = []
    if r.band_golden is not None:
        rows.append(_strip(r.band_golden, "GOLDEN edge band", (0, 255, 0)))
    rows.append(_strip(r.band_sample, "SAMPLE edge band", (0, 200, 255)))
    rows.append(_strip(heat, f"ANOMALY heatmap (TURBO)  full scale={vmax:.0f}L  "
                              f"threshold={r.threshold_L:.0f}L", (255, 255, 255)))
    rows.append(_strip(boxed, f"DETECTED  {r.n_anomalies} region(s)", (0, 0, 255)))

    sep = np.full((5, rows[0].shape[1], 3), 255, np.uint8)
    out = []
    for i, row in enumerate(rows):
        if i:
            out.append(sep)
        out.append(row)
    vis = cv2.vconcat(out)

    from main import _draw_label
    head = np.full((34, vis.shape[1], 3), 15, np.uint8)
    _draw_label(head, f"edge appearance scan along ROI   arc={len(r.arc_xy)}px   "
                      f"depth={r.cfg.depth_from_px}-{r.cfg.depth_to_px}px   "
                      f"noise={r.noise_L:.1f}L   found={r.n_anomalies}",
                (10, 24), 0.5, (255, 255, 255), 1)
    return cv2.vconcat([head, vis])


def draw_on_image(img: np.ndarray, r: EdgeScanResult, arc_color=(255, 0, 255)) -> np.ndarray:
    """把 ROI 弧線與偵測到的刃口異常畫回照片上 (標準品座標系)。"""
    vis = img.copy()
    cv2.polylines(vis, [r.arc_xy.round().astype(np.int32)], False, arc_color, 1, cv2.LINE_AA)
    for i, a in enumerate(r.anomalies, 1):
        if len(a.contour) >= 3:
            cv2.polylines(vis, [a.contour.round().astype(np.int32)], True, (0, 0, 255), 2,
                           cv2.LINE_AA)
        from main import _draw_label
        cx, cy = a.centroid_xy
        _draw_label(vis, f"E{i} {a.peak_k:.0f}x", (int(cx) + 8, int(cy)), 0.45, (0, 0, 255), 1)
    return vis


# =============================================================================
# CLI
# =============================================================================

def scan_sample(sample_path: str, golden_name: str = "default",
                 out_dir: str = None, cfg: EdgeScanConfig = None):
    """
    載入標準品檔 -> 分割並對齊樣品 -> 沿 ROI 掃描刃口外觀 -> 存圖。

    回傳 (EdgeScanResult, {檔名: 路徑})。
    """
    import os
    import main as core
    import inspection as insp

    prof = insp.load_golden(golden_name)
    if prof.roi is None:
        raise RuntimeError(f"標準品 '{golden_name}' 沒有設定 ROI —— "
                            f"刃口掃描需要知道要掃哪一段。請先框選 ROI。")

    golden = prof.result
    sample = insp.segment_one(sample_path, segmenter=prof.segmenter, scale=prof.scale)
    sample_used, M, _p90, _mir, _am, _ar = insp.align_to_golden(
        golden, sample, core.DEFAULT_CONFIG.alignment)

    h, w = golden.image.shape[:2]
    img_aligned = cv2.warpAffine(sample_used.image, M, (w, h), flags=cv2.INTER_LINEAR)
    mask_aligned = cv2.warpAffine(sample_used.mask, M, (w, h), flags=cv2.INTER_NEAREST)

    roi = prof.roi
    resampled, _ = core.canonical_resample(golden.contour, roi.n_points)
    arc = resampled[core.roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)]

    r = scan_edge(img_aligned, mask_aligned, arc,
                   golden_image=golden.image, golden_mask=golden.mask, cfg=cfg)

    stem = os.path.splitext(os.path.basename(sample_path))[0]
    out_dir = out_dir or os.path.join(insp.RESULT_ROOT, stem)
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "edge_scan": os.path.join(out_dir, f"{stem}_edgescan.png"),
        "edge_on_image": os.path.join(out_dir, f"{stem}_edgescan_on_image.png"),
    }
    core.imwrite_unicode(files["edge_scan"], render_edge_scan(r))
    core.imwrite_unicode(files["edge_on_image"], draw_on_image(img_aligned, r))
    return r, files


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="沿 ROI 掃描刃口外觀，抓輪廓沒變的裂痕/崩損 (見模組開頭的限制說明)")
    ap.add_argument("sample", help="待測樣品影像")
    ap.add_argument("--golden", default="default", help="標準品檔名稱")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--depth", default="2,46", help="取樣深度範圍 from,to (px)")
    ap.add_argument("--threshold-k", type=float, default=None,
                     help="門檻倍率 (預設 1.2 x 標準品最暗正常特徵)")
    a = ap.parse_args()

    d0, d1 = (int(v) for v in a.depth.split(","))
    cfg = EdgeScanConfig(depth_from_px=d0, depth_to_px=d1)
    if a.threshold_k is not None:
        cfg.threshold_k = a.threshold_k

    r, files = scan_sample(a.sample, a.golden, a.out_dir, cfg)
    print(f"ROI 弧長 {len(r.arc_xy)} px   取樣深度 {d0}-{d1} px   "
          f"有效區 {100.0 * r.valid.mean():.1f}%")
    print(f"標準品最暗正常特徵 {r.noise_L:.1f} L  ->  判定門檻 {r.threshold_L:.1f} L")
    print(f"樣品暗度 max {r.darkness[r.valid].max():.1f} L")
    if r.anomalies:
        print(f"\n偵測到 {r.n_anomalies} 塊刃口異常:")
        for i, an in enumerate(r.anomalies, 1):
            print(f"  E{i}  弧 {an.arc_from}-{an.arc_to} (長 {an.arc_to - an.arc_from} px)"
                  f"  深 {an.depth_from_px:.0f}-{an.depth_to_px:.0f} px"
                  f"  面積 {an.area_px2:.0f} px^2"
                  f"  峰值 {an.peak_darkness:.1f} L ({an.peak_k:.1f}x)")
    else:
        print("\n自動門檻沒有抓到異常 —— 這不代表沒有缺陷 (見模組開頭的限制說明)，"
              "請直接看 edgescan.png 的展開圖比對。")
    for k, v in files.items():
        print(f"  {k:14s}: {v}")


if __name__ == "__main__":
    main()

