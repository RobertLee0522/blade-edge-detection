"""
陶瓷刀刃缺角/裂痕影像比對檢測 -- 單檔案整合版。

輸入「標準品」與「待測樣品」兩張影像，依序完成:
  1. 分割與輪廓擷取
       - 真實照片: 用 SAM2 點擊式分割 (見 sam2_segment.py)
       - 合成測試圖/乾淨單色背景: 用本檔模組1 的灰階閾值分割
  2. ROI 選取 (讀取既有定義 / 指定矩形 / 互動式框選)
  3. 影像對齊 (ORB+RANSAC 與 PCA+ICP 兩種方法，自動比較選優)
  4. 缺陷偵測 (僅用輪廓幾何座標偏差，不看像素顏色/亮度，自動排除表面汙漬)
  5. 損耗百分比計算，並直接在樣品原始照片上圈出缺陷位置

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
from dataclasses import dataclass, field, asdict, replace as _dc_replace
from typing import List, Optional

import cv2
import numpy as np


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
    # 物體內部的洞 (裂痕/孔洞) 面積大於此值就保留下來，不要被閉運算填掉
    min_hole_area: float = 60.0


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
    min_defect_length_points: int = 6          # 判定為缺陷區段的最小長度 (取樣點數)
    nearest_point_search_window: int = 80      # 對應點搜尋窗口 (前後各多少點)

    # 沿法向量射線探測的最大距離 (像素)。大於此值的缺口會被截斷，
    # 應設得比預期最大缺角深度更大。
    max_probe_px: float = 250.0
    # 射線探測的步長 (像素)，越小越精準但越慢
    probe_step_px: float = 0.5

    # --- 缺陷門檻: 取「絕對下限」與「雜訊推估值」兩者較大者 ---
    # 絕對下限 (像素)，避免雜訊極小時門檻低到不合理
    min_deviation_px: float = 3.0
    # 雜訊門檻 = noise_sigma_k * 雜訊標準差。
    # 雜訊標準差怎麼來: 材料只會變少不會變多，所以「負偏差(樣品比標準品外凸)」
    # 在物理上不可能是真缺陷，必定是分割/對齊誤差。直接拿負偏差那半邊的分布
    # 反推雜訊大小，就得到一個由資料自己決定、不需人工猜的門檻。
    noise_sigma_k: float = 3.0
    # 若最終門檻仍低於「對齊殘差 * 此倍率」，就再往上提 (對齊誤差是偏差的下限)
    residual_guard_k: float = 1.0


@dataclass
class MaskDiffConfig:
    """
    遮罩相減偵測: 把對齊後的兩張實心遮罩直接相減，差在哪就是缺陷在哪。

    為什麼要有這個: 沿輪廓法向量掃描只看得到「外緣輪廓的位移」，
    對於 (a) 沒有貫穿到外緣的內部裂痕/孔洞、(b) 細長但很深的裂縫、
    (c) ROI 範圍以外的缺陷，統統看不到。遮罩相減沒有這些盲點。
    """
    enabled: bool = True

    # 對位容差 (像素): 邊界上小於此距離的差異視為對齊/分割誤差，不算缺陷。
    tolerance_px: float = 2.0
    # 容差會跟著實際對齊殘差走: tol = max(tolerance_px, residual_k * 對齊殘差)
    residual_k: float = 1.5
    # 容差上限，避免殘差爆掉時把真缺陷一起吃掉
    max_tolerance_px: float = 12.0

    # 差異區塊的面積下限 (像素^2)，小於此值視為雜點
    min_blob_area_px2: float = 80.0
    # 「核心種子」面積下限: 侵蝕掉容差後仍要留下這麼多面積，才承認是真缺陷。
    # 這一步是關鍵 —— 對齊誤差造成的是沿整圈邊界的一層薄邊，侵蝕後會整條消失；
    # 真裂痕就算很細，只要夠長夠深，核心仍然留得下來。
    min_core_area_px2: float = 10.0

    # 形態學清理 kernel (去單像素雜點)，0 = 不做
    open_kernel_px: int = 3
    # 區塊碰到標準品外緣多近就算「缺角」(否則歸類為內部裂痕/孔洞)
    edge_touch_px: float = 4.0

    # 缺陷「最粗處」至少要是容差的幾倍，否則歸類為 borderline (疑似對位誤差)。
    # 道理很簡單: 一塊差異區域如果最寬的地方也只有容差等級，那它和「邊界錯開
    # 一點點」在幾何上根本沒有區別，沒有證據說它是缺陷。真的缺角/裂痕會在
    # 某處明顯深過對位誤差。設 0 可關閉這個過濾。
    # 2.5 → 2.0: 實測薄片缺角 (最粗 8.79px，容差 ~3.75px) 在 2.5 倍率下
    # 仍被歸為 borderline；2.0 提供足夠的抗雜訊能力，同時能偵測到此類缺陷。
    min_thickness_k: float = 2.0

    # --- 封閉孔洞的影像證據 ---
    # 「樣品遮罩內部有個洞」不等於「這裡真的缺料」。實測同一片工件的兩張照片，
    # SAM2 在其中一張產生了 73 個假孔洞 (共 924 px^2)、另一張 0 個 —— 去原圖看
    # 那些位置是乾淨的陶瓷面。它們厚度達 2.4 倍容差，min_thickness_k 攔不住
    # (那道門檻擋的是「太薄」，而真裂痕正好又薄又長，方向相反)。
    #
    # 真正的分界是影像: 真的裂痕/孔洞在照片上是暗的 (縫隙會產生陰影)，分割雜訊
    # 造成的假洞則落在亮度均勻的表面上、跟周圍沒有兩樣。所以「四周都被樣品材料
    # 包起來」的差異區塊要再問一次影像: 這裡真的比周圍暗嗎? 不夠暗就不算缺陷。
    #
    # 只用在封閉區塊: 缺角缺的是輪廓，缺掉的地方露出來的是背景 (治具/牆)，
    # 亮度可能比工件亮也可能比它暗，拿明暗判斷沒有意義。
    require_hole_image_evidence: bool = True
    hole_evidence_gap_px: float = 2.0        # 洞與比較環之間的緩衝 (避開邊界過渡帶)
    hole_evidence_ring_px: float = 6.0       # 比較環的寬度
    hole_evidence_min_contrast: float = 6.0  # 亮度差的絕對下限 (0-255 灰階)
    hole_evidence_k: float = 2.0             # 亮度差至少要是環帶標準差的幾倍

    # 只回報缺料(missing)還是連多料(extra)一起回報
    report_extra: bool = True

    # 是否把偵測範圍限制在 roi (若有給的話)。預設 False: 遮罩相減本來就是為了
    # 抓 ROI 以外的缺陷 (內部裂痕、ROI 外的缺角) 而做的，這是它相對於沿輪廓
    # 掃描的優勢，不該預設關掉。設 True 才會把 ROI 弧線以外的差異區塊排除，
    # 適合「已知某些區域 (溝槽、內凹) 不可能有缺陷、只想看某一段輪廓」的場景 ——
    # 例如刀刃只有其中一段斜面是檢測重點，其餘造型不列入判定。
    restrict_to_roi: bool = False
    # restrict_to_roi=True 時，差異區塊的中心離 ROI 弧線的距離在此範圍內才算數
    # (實際採用的容許距離取這個值與「區塊尺寸的一半」兩者較大者，較大的區塊
    # 允許稍寬鬆一點，避免真的很大一塊缺角只因為中心點稍微偏遠就被排除)
    roi_margin_px: float = 30.0
    # 判定 NG 的最小缺陷面積比例 (%)；0 表示只要有任何倖存區塊就 NG
    ng_area_percent: float = 0.0

    # --- 結果可信度把關 ---
    # 遮罩相減的前提是「兩個形狀真的對得上」。對不上的時候，整圈邊界都會變成
    # 一堆假缺陷，數字看起來很嚇人但完全沒有意義。所以先檢查對位誤差:
    # 對位誤差 > max(絕對下限, 物體尺度 * 比例) 就把結果標成不可信，
    # 寧可說「這兩張沒對上」，也不要報一個錯的損耗%。
    max_trusted_residual_px: float = 8.0
    max_trusted_residual_frac: float = 0.02   # 相對於 sqrt(標準品面積)


@dataclass
class EvaluationConfig:
    # "contour_area" (預設): 缺損面積 / 標準品輪廓總面積 * 100
    #     -> 物理意義明確「這片刀比標準品少了百分之幾的材料」，沒有任何假設常數
    # "length":       缺陷弧長 / ROI 弧長 * 100  -> 這段邊緣有多少比例受損
    # "depth_band":   缺損面積 / (ROI 弧長 * reference_depth_px) * 100
    #                 -> 舊版定義，需自行指定基準深度，保留供相容/校正比較
    method: str = "contour_area"
    reference_depth_px: float = 40.0           # 僅 method="depth_band" 時使用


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
    mask_diff: MaskDiffConfig = field(default_factory=MaskDiffConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    auto_match: AutoMatchConfig = field(default_factory=AutoMatchConfig)


DEFAULT_CONFIG = Config()


# =============================================================================
# 1b. Unicode 安全的影像讀寫
# =============================================================================
# cv2.imread()/imwrite_unicode() 在 Windows 上底層用窄字元 (narrow char) 開檔，
# 路徑只要含中文/其他非 ASCII 字元就會直接失敗 —— 讀取回傳 None，
# 寫入回傳 False，兩者都「不丟例外」。這個專案裡沒有任何地方檢查這兩個
# 函式的回傳值，於是使用者看到的是「說存好了，其實什麼都沒寫」，
# 或「找不到輪廓」這種語意不相關的下游錯誤，完全找不到真正原因。
# 這裡改用 cv2.imencode/imdecode 配合一般 Python 檔案 I/O 繞過限制，
# 全專案的讀寫都應該走這兩個函式，不要再直接呼叫 cv2.imread/cv2.imwrite。

def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """cv2.imread 的 Unicode 路徑安全版本。讀不到回傳 None (與 cv2.imread 行為一致)。"""
    try:
        with open(path, "rb") as f:
            buf = np.frombuffer(f.read(), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """cv2.imwrite 的 Unicode 路徑安全版本。失敗會丟例外，不會靜默吞掉。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"影像編碼失敗 (副檔名 {ext}): {path}")
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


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


def compute_tangents_normals(points: np.ndarray, probe_px: float = 3.0):
    """
    計算封閉輪廓每個點的單位切線與單位外法向量。

    外法向量方向的判定用「多邊形本身」而不是形心:
    形心法 (法向量必須指向遠離形心) 只對凸形正確; 這片刀有很深的波浪凹槽，
    凹陷處的真實外法向量其實是朝向形心的，用形心法會整段判反。
    改成把輪廓柵格化後，實際往法向量方向試走一小段，
    有離開實心區才是「外側」，凹凸皆正確。
    """
    prev_pts = np.roll(points, 1, axis=0)
    next_pts = np.roll(points, -1, axis=0)
    tangents = next_pts - prev_pts
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    tangents = tangents / norms

    normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)

    pad = int(probe_px) + 4
    x0, y0 = np.floor(points.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(points.max(axis=0)).astype(int) + pad
    W, H = int(x1 - x0), int(y1 - y0)
    if W > 0 and H > 0:
        mask = np.zeros((H, W), np.uint8)
        poly = (points - [x0, y0]).round().astype(np.int32)
        cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 255)

        test = points + normals * probe_px - [x0, y0]
        tx = np.clip(np.round(test[:, 0]).astype(np.int32), 0, W - 1)
        ty = np.clip(np.round(test[:, 1]).astype(np.int32), 0, H - 1)
        still_inside = mask[ty, tx] > 0      # 往「外」走卻還在裡面 -> 方向反了
        normals[still_inside] *= -1.0
    else:
        centroid = points.mean(axis=0)
        dot = np.sum(normals * (points - centroid), axis=1)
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
        before = cleaned
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=cfg.morph_close_iter)
        # 閉運算會把內部裂痕填成實心，把夠大的洞挖回來 (見 restore_internal_holes)
        cleaned = restore_internal_holes(cleaned, before, cfg.min_hole_area)
    return cleaned


def restore_internal_holes(closed: np.ndarray, before_close: np.ndarray,
                            min_area: float = 60.0) -> np.ndarray:
    """
    把閉運算(CLOSE)不小心填掉的裂痕/孔洞還原回來。

    為什麼需要: CLOSE 是用來補平分割雜訊的鋸齒邊，但它同時也會把「比 kernel 窄」
    的縫隙全部填成實心 —— 一條 5px 寬的裂痕正好就是這種東西，直接被抹掉，
    後面再怎麼比對都不可能找得到它。這是原本嚴重裂痕檢測不出來的主因之一。

    區分真假的依據是面積: CLOSE 修掉的邊緣鋸齒是零碎的小塊 (通常 < 60px^2)，
    而一條值得報的裂痕面積遠大於此。所以比較 CLOSE 前後的差異，
    凡是面積 >= min_area 的區域就判定是真缺陷，挖回去；其餘保留 CLOSE 的修補。

    注意「貫穿到外緣的裂痕」也要還原 —— 它同樣是缺陷，只是形狀上是個窄凹口。
    """
    filled_in = cv2.bitwise_and(closed, cv2.bitwise_not(before_close))
    if not filled_in.any():
        return closed

    out = closed.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled_in, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 0
    return out


def extract_contour(image_path_or_array, cfg: PreprocessConfig = None) -> PreprocessResult:
    cfg = cfg or DEFAULT_CONFIG.preprocess

    if isinstance(image_path_or_array, str):
        image = imread_unicode(image_path_or_array, cv2.IMREAD_COLOR)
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

    # 只保留最大物體，但「不要」把輪廓填成實心 ——
    # 填實心會抹掉物體內部的裂痕/孔洞，那正是要偵測的缺陷。
    # 用外輪廓當範圍去 AND 原遮罩，內部的洞就完整保留下來。
    region = np.zeros_like(mask)
    cv2.drawContours(region, [largest], -1, 255, thickness=cv2.FILLED)
    clean_mask = cv2.bitwise_and(mask, region)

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


def refine_alignment_excluding_defects(sample_contour: np.ndarray, golden_contour: np.ndarray,
                                        M: np.ndarray, cfg: AlignmentConfig = None,
                                        n_points: int = 1000, sigma_k: float = 2.5,
                                        max_rounds: int = 2):
    """
    穩健化對齊: 缺角區域會把 ICP 拉歪 (缺角越大偏差越嚴重，誤差還會攤到其他部位)。

    作法: 用目前的轉換算出各點距離 -> 把明顯偏離的點視為「缺陷區」剔除 ->
    只用剩下的正常區域重新估計轉換。重複幾輪。

    回傳 (refined_M, refined_residual)
    """
    cfg = cfg or DEFAULT_CONFIG.alignment

    golden_rs = resample_plain(golden_contour, n_points)
    sample_rs = resample_plain(sample_contour, n_points)

    best_M = M
    best_res = _residual_after_transform(sample_contour, golden_contour, M, n_points)

    for _ in range(max_rounds):
        transformed = transform_points(sample_rs, best_M)
        idx, dist = nearest_points_bruteforce(transformed, golden_rs)

        med = float(np.median(dist))
        mad = float(np.median(np.abs(dist - med))) * 1.4826    # 穩健標準差
        if mad < 1e-6:
            break
        keep = dist < (med + sigma_k * mad)
        if keep.sum() < max(20, 0.5 * len(dist)):
            break   # 剔除太多就不可信，維持原轉換

        M_new = umeyama_similarity(sample_rs[keep], golden_rs[idx[keep]], with_scale=True)
        res_new = _residual_after_transform(sample_contour, golden_contour, M_new, n_points)

        # 只在「正常區域」的擬合確實變好時才接受
        t2 = transform_points(sample_rs, M_new)
        _, d2 = nearest_points_bruteforce(t2, golden_rs)
        if np.mean(d2[keep]) < np.mean(dist[keep]) - 1e-6:
            best_M, best_res = M_new, res_new
        else:
            break

    return best_M, best_res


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
    noise_sigma_px: float = 0.0        # 由負偏差推估的雜訊標準差
    threshold_px: float = 0.0          # 實際採用的缺陷判定門檻
    golden_area_px2: float = 0.0       # 標準品輪廓總面積 (損耗% 的分母)

    @property
    def total_defect_area_px2(self) -> float:
        return float(sum(s.area_px2 for s in self.defect_segments))

    @property
    def total_defect_arclength_px(self) -> float:
        return float(sum(s.arc_length_px for s in self.defect_segments))

    @property
    def roi_arclength_px(self) -> float:
        return self.ds_px * len(self.roi_indices)


def _probe_depth_along_normals(golden_pts: np.ndarray, normals: np.ndarray,
                                sample_contour: np.ndarray,
                                cfg: DefectDetectionConfig):
    """
    從每個標準品輪廓點沿法向量射線量測樣品邊緣的垂直位移。

    作法: 把樣品輪廓柵格化成實心遮罩，然後從標準品點出發
      - 若該點已在樣品內 -> 沿「外」法線走到離開樣品，走過的距離記為負 (樣品外凸)
      - 若該點在樣品外   -> 沿「內」法線走到進入樣品，走過的距離記為正 (材料缺損)

    回傳 (deviation, hit_points)，deviation 正值代表缺損。
    """
    golden_pts = np.asarray(golden_pts, dtype=np.float64)
    sample_contour = np.asarray(sample_contour, dtype=np.float64)

    # 建立涵蓋兩者的座標框 (含邊界餘裕)
    pad = int(cfg.max_probe_px) + 8
    all_pts = np.vstack([golden_pts, sample_contour])
    x0, y0 = np.floor(all_pts.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(all_pts.max(axis=0)).astype(int) + pad
    W, H = int(x1 - x0), int(y1 - y0)

    mask = np.zeros((H, W), np.uint8)
    poly = (sample_contour - [x0, y0]).round().astype(np.int32)
    cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 255)
    inside = mask > 0

    steps = np.arange(0.0, cfg.max_probe_px, cfg.probe_step_px)
    m = len(golden_pts)
    local = golden_pts - [x0, y0]

    def sample_at(offsets):
        """offsets: (m, T, 2) -> (m, T) 布林，是否落在樣品實心區內"""
        xs = np.clip(np.round(offsets[..., 0]).astype(np.int32), 0, W - 1)
        ys = np.clip(np.round(offsets[..., 1]).astype(np.int32), 0, H - 1)
        return inside[ys, xs]

    # 起點是否已在樣品內
    start_inside = sample_at(local[:, None, :])[:, 0]

    deviation = np.zeros(m, dtype=np.float64)
    hits = golden_pts.copy()

    # (a) 起點在外 -> 往內走找進入點 = 缺損深度 (正)
    out_idx = np.where(~start_inside)[0]
    if len(out_idx):
        pts = local[out_idx][:, None, :] - normals[out_idx][:, None, :] * steps[None, :, None]
        ins = sample_at(pts)
        found = ins.any(axis=1)
        first = np.argmax(ins, axis=1)
        d = np.where(found, steps[first], cfg.max_probe_px)
        deviation[out_idx] = d
        hits[out_idx] = golden_pts[out_idx] - normals[out_idx] * d[:, None]

    # (b) 起點在內 -> 往外走找離開點 = 外凸量 (負)
    in_idx = np.where(start_inside)[0]
    if len(in_idx):
        pts = local[in_idx][:, None, :] + normals[in_idx][:, None, :] * steps[None, :, None]
        outs = ~sample_at(pts)
        found = outs.any(axis=1)
        first = np.argmax(outs, axis=1)
        d = np.where(found, steps[first], cfg.max_probe_px)
        deviation[in_idx] = -d
        hits[in_idx] = golden_pts[in_idx] + normals[in_idx] * d[:, None]

    return deviation, hits


def detect_defects(golden_contour: np.ndarray, sample_contour_aligned: np.ndarray,
                    roi: RoiDefinition, cfg: DefectDetectionConfig = None,
                    alignment_residual_px: float = 0.0) -> DefectResult:
    """
    golden_contour: 標準品原始輪廓點
    sample_contour_aligned: 已透過 transform_points 轉換到標準品座標系的樣品輪廓點
    roi: 定義於標準品座標系上的 RoiDefinition
    alignment_residual_px: 對齊殘差，用來確保門檻不會低於對齊誤差本身

    逐點沿標準品輪廓外法向量方向，找樣品輪廓上對應的最近點 (限制搜尋窗口)，
    有號偏差 = (標準點 - 樣品對應點) 投影到外法向量，> 0 代表材料缺損。

    門檻不再是寫死的常數，而是由資料推估:
      材料只會變少不會變多 -> 負偏差必定是雜訊 -> 用負偏差反推雜訊標準差 sigma
      門檻 = max(絕對下限, k*sigma, 對齊殘差*k2)
    """
    cfg = cfg or DEFAULT_CONFIG.defect

    golden_resampled, _ = canonical_resample(golden_contour, roi.n_points)
    sample_resampled, _ = canonical_resample(sample_contour_aligned, roi.n_points)

    _, golden_normals = compute_tangents_normals(golden_resampled)

    indices = roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)
    m = len(indices)

    golden_roi_pts = golden_resampled[indices]
    roi_normals = golden_normals[indices]

    # --- 沿法向量射線量測「垂直深度」---
    # 為什麼不用最近點: 缺口中央的標準品點，其最近的樣品輪廓點會是缺口的「側壁」
    # 而不是正下方的底部，量到的距離遠小於真實深度 (實測半徑22px的缺角只量到約10px)。
    # 改成從標準品點沿內法線方向前進，直到進入樣品實心區域，走過的距離才是真實缺損深度。
    raw_deviation, matched_pts = _probe_depth_along_normals(
        golden_roi_pts, roi_normals, sample_contour_aligned, cfg)

    smoothed = smooth_linear(raw_deviation, cfg.smoothing_window)

    cum, seg_len = cumulative_arclength(golden_resampled, closed=True)
    total_arclength = cum[-1] + seg_len[-1]
    ds = total_arclength / roi.n_points

    # --- 由負偏差推估雜訊標準差 ---
    # 負偏差 = 樣品比標準品外凸，材料不可能自己長回來，所以這些必定是誤差。
    # 用它們的 RMS 當作雜訊尺度 (以 0 為中心，因為理想無雜訊時應該全為 0)。
    negatives = smoothed[smoothed < 0]
    if len(negatives) >= 5:
        noise_sigma = float(np.sqrt(np.mean(negatives ** 2)))
    else:
        noise_sigma = 0.0

    threshold = max(
        cfg.min_deviation_px,
        cfg.noise_sigma_k * noise_sigma,
        cfg.residual_guard_k * float(alignment_residual_px),
    )

    above_thresh = smoothed > threshold
    runs = find_true_runs(above_thresh, min_length=cfg.min_defect_length_points)

    segments = []
    for (a, b) in runs:
        # 面積只計「超出門檻的部分」，避免把門檻以下的雜訊底墊一起算進去
        seg_dev = np.clip(smoothed[a:b + 1] - threshold, 0.0, None)
        area = float(np.sum(seg_dev) * ds)
        arc_len = float((b - a + 1) * ds)
        segments.append(DefectSegment(
            local_start=a, local_end=b,
            arc_length_px=arc_len, area_px2=area,
            max_deviation_px=float(np.max(smoothed[a:b + 1])),
        ))

    golden_area = abs(polygon_signed_area(golden_resampled))

    return DefectResult(
        roi_indices=indices, golden_roi_pts=golden_roi_pts,
        sample_matched_pts=matched_pts, deviation_raw=raw_deviation,
        deviation_smoothed=smoothed, ds_px=ds, defect_segments=segments,
        noise_sigma_px=noise_sigma, threshold_px=threshold,
        golden_area_px2=golden_area,
    )


# =============================================================================
# 6b. 模組 4b: 遮罩相減偵測 (兩個對齊好的輪廓直接相減)
# =============================================================================

@dataclass
class DiffBlob:
    """一塊差異區域。"""
    kind: str                  # "missing" (缺料) / "extra" (多料)
    category: str              # "chip" (缺角，接觸外緣) / "crack_or_hole" (內部裂痕/孔洞)
    area_px2: float
    bbox: tuple                # (x, y, w, h)，位於「補邊後的標準品座標系」
    centroid: tuple
    max_thickness_px: float    # 區塊內切圓直徑 = 最粗的地方
    length_px: float           # 區塊最長邊 (裂痕的長度)
    in_roi: bool
    contour: np.ndarray        # 區塊外框，標準品原始座標系
    borderline: bool = False   # 最粗處仍在容差等級 -> 疑似對位誤差，不計入缺陷
    out_of_scope: bool = False # cfg.restrict_to_roi=True 時，在 ROI 外 -> 不計入缺陷
    no_evidence: bool = False  # 封閉孔洞，但影像上不比周圍暗 -> 疑似分割雜訊，不計入缺陷
    enclosed: bool = False     # 四周都被樣品材料包起來 (沒有連通到外部背景)
    evidence_contrast: float = 0.0   # 周圍亮度 - 洞內亮度 (正值 = 洞比較暗)
    evidence_needed: float = 0.0     # 這一塊要通過所需的亮度差


@dataclass
class MaskDiffResult:
    golden_mask: np.ndarray            # 補邊後的標準品實心遮罩
    sample_mask_aligned: np.ndarray    # 對齊到標準品座標系後的樣品遮罩
    missing_mask: np.ndarray           # 缺料 (標準品有、樣品沒有)
    extra_mask: np.ndarray             # 多料 (樣品有、標準品沒有)
    blobs: List[DiffBlob]
    tolerance_px: float
    pad: int
    golden_area_px2: float
    residual_px: float = 0.0        # 實際採用的對位誤差 (p90)
    trusted: bool = True            # 兩個形狀有沒有真的對上
    trust_limit_px: float = 0.0     # 判定可信與否的門檻
    roi_arc: np.ndarray = None      # ROI 弧線 (補邊座標系)，沒設 ROI 就是 None

    @property
    def missing_blobs(self) -> List["DiffBlob"]:
        """真正認定為缺陷的缺料區塊 (已排除 borderline / 範圍外 / 無影像證據)。"""
        return [b for b in self.blobs
                if b.kind == "missing" and not b.borderline
                and not b.out_of_scope and not b.no_evidence]

    @property
    def borderline_blobs(self) -> List["DiffBlob"]:
        """疑似對位誤差的薄片: 有差異但薄到與錯位無法區分，單獨列出供人判斷。"""
        return [b for b in self.blobs
                if b.kind == "missing" and b.borderline and not b.out_of_scope]

    @property
    def no_evidence_blobs(self) -> List["DiffBlob"]:
        """封閉孔洞但影像上不比周圍暗: 疑似分割雜訊，單獨列出供人判斷。"""
        return [b for b in self.blobs
                if b.kind == "missing" and b.no_evidence
                and not b.out_of_scope and not b.borderline]

    @property
    def no_evidence_area_px2(self) -> float:
        return float(sum(b.area_px2 for b in self.no_evidence_blobs))

    @property
    def borderline_area_px2(self) -> float:
        return float(sum(b.area_px2 for b in self.borderline_blobs))

    @property
    def out_of_scope_blobs(self) -> List["DiffBlob"]:
        """落在偵測範圍 (ROI) 之外的差異區塊: 有差異，但依規則不列入判定。"""
        return [b for b in self.blobs if b.kind == "missing" and b.out_of_scope]

    @property
    def out_of_scope_area_px2(self) -> float:
        return float(sum(b.area_px2 for b in self.out_of_scope_blobs))

    @property
    def extra_blobs(self) -> List["DiffBlob"]:
        return [b for b in self.blobs if b.kind == "extra" and not b.out_of_scope]

    @property
    def missing_area_px2(self) -> float:
        return float(sum(b.area_px2 for b in self.missing_blobs))

    @property
    def extra_area_px2(self) -> float:
        return float(sum(b.area_px2 for b in self.extra_blobs))

    @property
    def area_loss_percent(self) -> float:
        denom = self.golden_area_px2 if self.golden_area_px2 > 1e-9 else 1.0
        return 100.0 * self.missing_area_px2 / denom

    @property
    def max_thickness_px(self) -> float:
        return max((b.max_thickness_px for b in self.missing_blobs), default=0.0)


def _keep_components_with_seed(full: np.ndarray, seed: np.ndarray,
                                min_area: float):
    """
    形態學重建: 保留 full 之中「含有 seed 像素」且面積夠大的連通塊，
    回傳 (清理後的遮罩, [每塊的 stats])。

    為什麼要這樣做而不是直接對 full 侵蝕: 侵蝕會把缺陷本身縮小，
    面積與深度都會低估。改成用侵蝕結果當「種子」判斷真假，
    真的缺陷則以完整原始形狀回報。
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(full, 8)
    out = np.zeros_like(full)
    kept = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp = labels == i
        if not seed[comp].any():
            continue                      # 只是對齊誤差造成的薄邊，整條被容差吃掉
        out[comp] = 255
        kept.append((i, stats[i], centroids[i], comp))
    return out, kept


def _aligned_sample_gray(sample, align_matrix: np.ndarray, shape, pad: int):
    """把樣品的灰階影像用同一個轉換搬到補邊後的標準品座標系 (拿不到就回 None)。"""
    gray = getattr(sample, "gray", None)
    if gray is None:
        img = getattr(sample, "image", None)
        if img is None:
            return None
        gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_BGR2GRAY)
    H, W = shape
    T = np.array([[1.0, 0.0, pad], [0.0, 1.0, pad]])
    M = compose_affine(T, align_matrix)
    return cv2.warpAffine(np.asarray(gray), to_2x3(M), (W, H),
                           flags=cv2.INTER_LINEAR, borderValue=0)


def _hole_image_evidence(gray: np.ndarray, comp: np.ndarray,
                          material: np.ndarray, cfg: "MaskDiffConfig"):
    """
    問影像: 這個封閉孔洞真的比周圍暗嗎?

    把洞往外推 gap 當緩衝 (避開分割邊界的過渡帶)，再往外推 ring 取一圈比較環，
    環只取「樣品確實有材料」的地方，然後比較環與洞內的平均亮度。

    回傳 (夠暗嗎, 亮度差, 需要的亮度差)。亮度差 = 環平均 - 洞內平均，正值代表
    洞比周圍暗。門檻同時看絕對值與環帶自身的標準差 —— 表面紋理越雜，要求越高。

    **拿不到影像或環帶取樣不足時回傳 True (視為有證據)**: 沒有東西可看的時候
    寧可保留這個缺陷讓人去確認，也不要靜靜地把它吃掉。
    """
    if gray is None:
        return True, 0.0, 0.0

    ys, xs = np.nonzero(comp)
    if len(ys) < 4:
        return True, 0.0, 0.0

    gap = max(1, int(round(cfg.hole_evidence_gap_px)))
    out = gap + max(1, int(round(cfg.hole_evidence_ring_px)))
    m = out + 2
    y0, y1 = max(0, int(ys.min()) - m), min(comp.shape[0], int(ys.max()) + m + 1)
    x0, x1 = max(0, int(xs.min()) - m), min(comp.shape[1], int(xs.max()) + m + 1)

    sub = comp[y0:y1, x0:x1].astype(np.uint8)
    g = gray[y0:y1, x0:x1]
    mat = material[y0:y1, x0:x1] > 0

    def _disk(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    inner = cv2.dilate(sub, _disk(gap)) > 0
    outer = cv2.dilate(sub, _disk(out)) > 0
    ring = outer & ~inner & mat
    inside = sub > 0

    if int(ring.sum()) < 12:
        return True, 0.0, 0.0

    ring_vals = g[ring].astype(np.float64)
    contrast = float(ring_vals.mean() - float(g[inside].astype(np.float64).mean()))
    needed = max(float(cfg.hole_evidence_min_contrast),
                 float(cfg.hole_evidence_k) * float(ring_vals.std()))
    return bool(contrast >= needed), contrast, needed


def _aligned_mask_pair(golden, sample, align_matrix: np.ndarray, pad: int = 64,
                        open_kernel_px: int = 0):
    """把兩張遮罩放到同一個 (補過邊的) 標準品座標系上。回傳 (golden_mask, sample_mask)。"""
    gmask = ((np.asarray(golden.mask) > 0) * 255).astype(np.uint8)
    smask = ((np.asarray(sample.mask) > 0) * 255).astype(np.uint8)

    gh, gw = gmask.shape[:2]
    H, W = gh + 2 * pad, gw + 2 * pad
    g = np.zeros((H, W), np.uint8)
    g[pad:pad + gh, pad:pad + gw] = gmask

    T = np.array([[1.0, 0.0, pad], [0.0, 1.0, pad]])       # 平移到補邊後的畫布
    M = compose_affine(T, align_matrix)                    # 樣品 -> 補邊標準品
    s = cv2.warpAffine(smask, to_2x3(M), (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    s = ((s > 127) * 255).astype(np.uint8)

    if open_kernel_px >= 3:
        k = open_kernel_px | 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        g = cv2.morphologyEx(g, cv2.MORPH_OPEN, ker)
        s = cv2.morphologyEx(s, cv2.MORPH_OPEN, ker)
    return g, s


def _boundary(mask: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def robust_boundary_residual(golden, sample, align_matrix: np.ndarray,
                              percentile: float = 90.0) -> float:
    """
    量「兩個形狀對得有多準」，而且不會被缺陷本身汙染。

    為什麼不直接用 compare_and_align 回報的殘差: 那個殘差是輪廓點到輪廓點的
    平均距離，樣品輪廓一旦鑽進裂痕裡，那些點在標準品上根本沒有對應點，
    距離動輒好幾十 px，整個平均就被拉高。而缺陷偵測的門檻又是跟著殘差走的
    —— 結果變成「缺陷越嚴重 -> 殘差越大 -> 門檻越高 -> 越測不到」，
    本末倒置，嚴重裂痕反而被自己的存在給藏起來。

    改用「標準品邊界上每一點到樣品邊界的距離」的分位數。缺陷只佔邊界的一小段
    (半徑 22px 的缺角在 1400 點的輪廓上也才約 3%)，取 p90 既避開缺陷的汙染，
    又能反映刀尖/刀跟這種「相似轉換補不完」的系統性偏差 —— 中位數會低估它，
    導致兩端沿著邊界留下一整條假缺陷。
    """
    g, s = _aligned_mask_pair(golden, sample, align_matrix)
    gb, sb = _boundary(g), _boundary(s)
    if not gb.any() or not sb.any():
        return 0.0
    dist_to_sample = cv2.distanceTransform(cv2.bitwise_not(sb), cv2.DIST_L2, 5)
    d = dist_to_sample[gb > 0]
    if d.size == 0:
        return 0.0
    return float(np.percentile(d, percentile))


def detect_defects_by_mask_diff(golden, sample, align_matrix: np.ndarray,
                                 roi: RoiDefinition = None,
                                 cfg: MaskDiffConfig = None,
                                 alignment_residual_px: float = 0.0) -> MaskDiffResult:
    """
    把樣品遮罩對齊到標準品座標系，然後兩張實心遮罩直接相減。

        missing = 標準品 AND NOT 樣品    -> 材料缺損 (缺角、裂痕、孔洞)
        extra   = 樣品 AND NOT 標準品    -> 多出來的料 (通常是分割/對齊誤差或毛邊)

    直接相減的問題是: 對齊誤差會在整圈邊界留下一層 1~3px 的薄邊，全部都會變成
    假缺陷。解法不是把差異侵蝕掉 (那會低估真缺陷)，而是用侵蝕結果當「種子」:

        core = 標準品 AND NOT dilate(樣品, tol)

    也就是「離樣品任何材料都超過 tol 遠」的地方才算數。沿邊界的薄邊寬度 < tol，
    在 core 裡會整條消失；真裂痕就算只有 6px 寬，tol=2 時核心還留 2px，
    仍然會被保留，而且回報的是它未被侵蝕的完整形狀。

    重點: 這裡用的是分割出來的 mask 而不是重新填滿的輪廓多邊形 ——
    mask 保留了物體內部的洞，所以「沒有貫穿到外緣的內部裂痕」也看得到。
    輪廓 (RETR_EXTERNAL) 會把內部的洞填掉，那才是原本檢測不出裂痕的主因之一。
    """
    cfg = cfg or DEFAULT_CONFIG.mask_diff

    # 留邊，避免樣品轉過來之後超出標準品畫布被裁掉
    pad = 64
    g, s = _aligned_mask_pair(golden, sample, align_matrix, pad, cfg.open_kernel_px)

    # 容差跟著「不受缺陷汙染的」對位誤差走 (見 robust_boundary_residual)。
    # 呼叫端沒給就自己算，避免被 ICP 殘差灌水。
    res = float(alignment_residual_px)
    if res <= 0.0:
        res = robust_boundary_residual(golden, sample, align_matrix)
    tol = float(np.clip(max(cfg.tolerance_px, cfg.residual_k * res),
                        cfg.tolerance_px, cfg.max_tolerance_px))
    r = max(1, int(round(tol)))
    ker_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    g_dil = cv2.dilate(g, ker_tol)
    s_dil = cv2.dilate(s, ker_tol)

    missing_full = cv2.bitwise_and(g, cv2.bitwise_not(s))
    missing_core = cv2.bitwise_and(g, cv2.bitwise_not(s_dil))
    extra_full = cv2.bitwise_and(s, cv2.bitwise_not(g))
    extra_core = cv2.bitwise_and(s, cv2.bitwise_not(g_dil))

    missing, missing_kept = _keep_components_with_seed(
        missing_full, missing_core > 0, cfg.min_blob_area_px2)
    if cfg.report_extra:
        extra, extra_kept = _keep_components_with_seed(
            extra_full, extra_core > 0, cfg.min_blob_area_px2)
    else:
        extra, extra_kept = np.zeros_like(extra_full), []

    # 樣品的外部背景 (從畫布四周淹進來)。四周碰不到它的差異區塊 = 被樣品材料
    # 整個包起來的封閉孔洞 —— 這種才適合用「影像上是不是比較暗」來查證。
    # 用連通性判定而不是「離標準品外緣多近」: 實測有個封閉孔洞剛好落在外緣
    # 4px 內，被歸類成缺角，於是逃過了孔洞該有的檢查。
    s_bg = (s == 0).astype(np.uint8)
    n_bg, bg_lab = cv2.connectedComponents(s_bg, 8)
    border_ids = set(np.unique(np.concatenate([
        bg_lab[0, :], bg_lab[-1, :], bg_lab[:, 0], bg_lab[:, -1]])).tolist()) - {0}
    exterior = np.isin(bg_lab, list(border_ids)) if border_ids else np.zeros_like(s, bool)
    exterior_dil = cv2.dilate(exterior.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0

    sample_gray = _aligned_sample_gray(sample, align_matrix, g.shape, pad)

    # 標準品外緣 (用來分辨「缺角」與「內部裂痕/孔洞」)
    edge = _boundary(g)
    et = max(1, int(round(cfg.edge_touch_px)))
    edge_band = cv2.dilate(edge, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * et + 1, 2 * et + 1))) > 0

    # ROI 矩形 (標準品原始座標系) -> 補邊座標系
    # ROI 的判定用「離 ROI 弧線的實際距離」，不是外框矩形 ——
    # 一段斜的對角弧線，外框矩形會涵蓋一大片跟弧線本身完全無關的區域
    # (實測: 一塊離弧線 82px 遠、明顯是別的地方的差異，因為落在寬鬆的外框
    # 矩形內而被誤判成「在 ROI 內」)。改成量測到弧線折線本身的最近距離。
    arc_pts_padded = None
    if roi is not None and getattr(roi, "n_points", None):
        roi_resampled, _ = canonical_resample(golden.contour, roi.n_points)
        roi_indices = roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)
        arc_pts_padded = roi_resampled[roi_indices] + [pad, pad]

    def _blob_in_roi(cx, cy, x, y, w, h):
        if arc_pts_padded is None:
            return True
        # 容許的離弧距離: 物體特徵尺度的一個合理比例，蓋得住真缺陷的深度，
        # 又不會鬆到把別的區域也算進來。用區塊自身尺寸再加個底限，
        # 較大的區塊 (可能是明顯的缺角) 容許稍寬鬆一點。
        margin = max(cfg.roi_margin_px, 0.5 * max(w, h))
        d = np.min(np.linalg.norm(arc_pts_padded - [cx, cy], axis=1))
        return bool(d <= margin)

    def _build(kept, kind, mask_img):
        blobs = []
        for (_lab, st, cen, comp) in kept:
            x, y, w, h, area = (int(st[cv2.CC_STAT_LEFT]), int(st[cv2.CC_STAT_TOP]),
                                int(st[cv2.CC_STAT_WIDTH]), int(st[cv2.CC_STAT_HEIGHT]),
                                float(st[cv2.CC_STAT_AREA]))
            sub = (comp[y:y + h, x:x + w] * 255).astype(np.uint8)
            # 內切圓半徑 -> 最粗處的寬度 (裂痕會很小，缺角會很大)
            dt = cv2.distanceTransform(cv2.copyMakeBorder(sub, 1, 1, 1, 1,
                                                           cv2.BORDER_CONSTANT, value=0),
                                        cv2.DIST_L2, 5)
            thickness = float(dt.max() * 2.0)

            touches = bool(edge_band[comp].any()) if kind == "missing" else True
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
                c += [x, y]
                contour_golden = c - [pad, pad]     # 回到標準品原始座標系
            else:
                contour_golden = np.zeros((0, 2), np.float64)

            # 最粗處僅達容差等級 -> 與「邊界錯開一點」在幾何上無從區分
            borderline = (kind == "missing" and cfg.min_thickness_k > 0 and
                          thickness < cfg.min_thickness_k * tol)
            in_roi = _blob_in_roi(cen[0], cen[1], x, y, w, h)
            out_of_scope = bool(cfg.restrict_to_roi and arc_pts_padded is not None and not in_roi)

            # 封閉孔洞 (四周都是樣品材料) 要有影像證據才算缺陷
            enclosed = bool(kind == "missing" and not exterior_dil[comp].any())
            no_evidence, contrast, needed = False, 0.0, 0.0
            if enclosed and cfg.require_hole_image_evidence and not borderline:
                has_ev, contrast, needed = _hole_image_evidence(
                    sample_gray, comp, s > 0, cfg)
                no_evidence = not has_ev

            blobs.append(DiffBlob(
                kind=kind, borderline=borderline, out_of_scope=out_of_scope,
                no_evidence=no_evidence, enclosed=enclosed,
                evidence_contrast=float(contrast), evidence_needed=float(needed),
                category=("chip" if touches else "crack_or_hole") if kind == "missing" else "extra",
                area_px2=area, bbox=(x, y, w, h),
                centroid=(float(cen[0]), float(cen[1])),
                max_thickness_px=thickness,
                length_px=float(max(w, h)),
                in_roi=in_roi,
                contour=contour_golden,
            ))
        return blobs

    blobs = _build(missing_kept, "missing", missing) + _build(extra_kept, "extra", extra)
    blobs.sort(key=lambda b: (b.kind != "missing",
                              b.borderline or b.out_of_scope or b.no_evidence,
                              -b.area_px2))

    # borderline / 範圍外 / 無影像證據的區塊不算缺陷，也不該塗在 missing/extra
    # 圖層上誤導人
    for b in blobs:
        if (b.borderline or b.out_of_scope or b.no_evidence) and len(b.contour) >= 3:
            layer = missing if b.kind == "missing" else extra
            cv2.drawContours(layer, [(b.contour + [pad, pad]).round().astype(np.int32)],
                              -1, 0, thickness=cv2.FILLED)

    golden_area = float(np.count_nonzero(g))

    # 對位誤差大到一定程度，相減出來的東西就只是「沒對上」而不是缺陷
    trust_limit = max(cfg.max_trusted_residual_px,
                      cfg.max_trusted_residual_frac * float(np.sqrt(max(golden_area, 1.0))))

    return MaskDiffResult(
        golden_mask=g, sample_mask_aligned=s,
        missing_mask=missing, extra_mask=extra,
        blobs=blobs, tolerance_px=tol, pad=pad, golden_area_px2=golden_area,
        residual_px=res, trusted=bool(res <= trust_limit), trust_limit_px=trust_limit,
        roi_arc=arc_pts_padded,
    )


def save_diff_debug_image(diff: MaskDiffResult, out_path: str) -> str:
    """
    把「相減過程」畫成一張圖存檔，方便直接確認是不是真的對上了:
      白 = 兩者都有材料 / 紅 = 缺料 / 藍 = 多料 / 灰 = 容差內忽略掉的薄邊
    """
    g, s = diff.golden_mask > 0, diff.sample_mask_aligned > 0
    vis = np.zeros((*g.shape, 3), np.uint8)
    vis[g & s] = (200, 200, 200)
    vis[(g ^ s)] = (90, 90, 90)                       # 差異但被容差吃掉的部分
    vis[diff.missing_mask > 0] = (0, 0, 255)
    vis[diff.extra_mask > 0] = (255, 120, 0)

    _draw_label(vis, f"missing(red) {diff.missing_area_px2:.0f}px^2  "
                     f"extra(blue) {diff.extra_area_px2:.0f}px^2  "
                     f"tol={diff.tolerance_px:.1f}px",
                (12, 34), 0.6, (255, 255, 255), 2)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    imwrite_unicode(out_path, vis)
    return out_path


def _deviation_colorbar(vmax: float, tol: float, height: int) -> np.ndarray:
    """熱圖右側的色階尺，把顏色對應回實際的 px 深度 (否則顏色只是好看)。"""
    strip = np.full((height, 118, 3), 25, np.uint8)
    y0, y1 = 34, height - 22
    if y1 - y0 < 20:
        return strip

    ramp = np.linspace(255, 0, y1 - y0).astype(np.uint8).reshape(-1, 1)
    strip[y0:y1, 12:36] = cv2.applyColorMap(np.repeat(ramp, 24, axis=1),
                                             cv2.COLORMAP_TURBO)
    cv2.rectangle(strip, (12, y0), (35, y1 - 1), (90, 90, 90), 1)
    cv2.putText(strip, "depth px", (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (235, 235, 235), 1, cv2.LINE_AA)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(round(y1 - frac * (y1 - y0)))
        cv2.line(strip, (36, yy), (42, yy), (200, 200, 200), 1)
        cv2.putText(strip, f"{frac * vmax:.1f}", (46, yy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (215, 215, 215), 1, cv2.LINE_AA)

    # 容差線: 這條線以上的顏色才「深過對位誤差」，是判讀熱圖最重要的參考
    if 0.0 < tol < vmax:
        yy = int(round(y1 - (tol / vmax) * (y1 - y0)))
        cv2.line(strip, (6, yy), (40, yy), (255, 255, 255), 2)
        cv2.putText(strip, "tol", (46, yy - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return strip


def _heatmap_header(width: int, text: str, height: int = 34) -> np.ndarray:
    """熱圖上方的說明列。字太長就自動縮小，不要讓它被畫布邊緣切掉。"""
    band = np.full((height, width, 3), 15, np.uint8)
    scale = 0.5
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if tw > width - 20:
        scale = max(0.28, scale * (width - 20) / float(tw))
    cv2.putText(band, text, (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), 1, cv2.LINE_AA)
    return band


def build_deviation_heatmap(diff: MaskDiffResult, vmax: float = None,
                             annotate: bool = True) -> np.ndarray:
    """
    邊界偏差熱圖 —— 不做任何二值判定，直接把「缺料有多深」畫成連續色階。

    相減圖 (save_diff_debug_image) 是二值的: 一塊差異不是缺陷就是雜訊。
    被 tolerance / min_thickness_k / restrict_to_roi 三道門檻篩掉的東西
    在那張圖上完全看不到 (missing_mask 甚至會被清成全黑)，人也就無從判斷
    門檻到底調得對不對 —— 「明明肉眼看得到卻回報 OK」就是這樣來的。

    熱圖不篩任何東西:

        每個「標準品有、樣品沒有」的像素，值 = 離最近的樣品材料多遠 (px)
                                            = 這個位置被啃掉多深

    顏色用 TURBO (深藍 0 -> 綠 -> 黃 -> 紅 最深)。白色等高線畫在
    「深度 = 對位容差」的位置: 線包起來的區域深過對位誤差，是真的少料;
    線外的薄邊與「邊界錯開一點」在幾何上無從區分。

    annotate=True 會把每一塊差異都框出來並標上最大深度與判定結果
    (DEFECT / BORDERLINE / OUT-OF-ROI)，包含那些不列入 verdict 的，
    所以可以直接看出是哪一道門檻擋掉了你想抓的缺陷。
    """
    g = diff.golden_mask > 0
    s = diff.sample_mask_aligned > 0
    tol = float(diff.tolerance_px)
    pad = int(diff.pad)

    # 缺料深度場: 到最近「樣品材料」的距離，只在標準品輪廓內部有意義
    depth = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5)
    depth = np.where(g, depth, 0.0).astype(np.float32)

    if vmax is None:
        vmax = max(float(depth.max()), 2.0 * tol, 1.0)

    norm = np.clip(depth / vmax, 0.0, 1.0)
    heat = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)

    # 刀片以外塗深灰: 背景的深度也是 0，不塗掉會跟「刀片內部完全對上」同色
    heat[~g] = (45, 45, 45)

    # 標準品外緣 + 容差等高線
    cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(heat, cnts, -1, (185, 185, 185), 1)
    if tol > 0:
        iso, _ = cv2.findContours((depth >= tol).astype(np.uint8),
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heat, iso, -1, (255, 255, 255), 1)

    # 多料區只描邊，不進色階 —— 它跟「缺料深度」不是同一個量，混在一起會誤導
    ext = (s & ~g).astype(np.uint8)
    if ext.any():
        ec, _ = cv2.findContours(ext, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heat, ec, -1, (255, 170, 0), 1)

    # ROI 弧線 (洋紅): 只有這一段刃口上的缺陷會列入 verdict。
    # 畫出來才看得出「判 OK」是因為真的沒缺陷，還是因為範圍框錯了。
    if diff.roi_arc is not None and len(diff.roi_arc) >= 2:
        cv2.polylines(heat, [np.asarray(diff.roi_arc).round().astype(np.int32)],
                       False, (255, 0, 255), 2, cv2.LINE_AA)

    n_def = n_border = n_out = n_noev = 0
    if annotate:
        order = [b for b in diff.blobs if b.kind == "missing"]
        order.sort(key=lambda b: -b.area_px2)
        for i, b in enumerate(order, 1):
            x, y, w, h = (int(v) for v in b.bbox)
            # 只量這一塊自己的深度，不含 bbox 內剛好路過的鄰居
            dmax = 0.0
            if len(b.contour) >= 3:
                m = np.zeros(depth.shape, np.uint8)
                cv2.drawContours(m, [(b.contour + [pad, pad]).round().astype(np.int32)],
                                  -1, 255, cv2.FILLED)
                if (m > 0).any():
                    dmax = float(depth[m > 0].max())
            if dmax <= 0.0:
                dmax = float(b.max_thickness_px)

            if b.out_of_scope:
                tag, col = "OUT-OF-ROI", (80, 170, 255)
                n_out += 1
            elif b.borderline:
                tag, col = "BORDERLINE", (0, 235, 235)
                n_border += 1
            elif b.no_evidence:
                tag, col = "NO-EVIDENCE", (170, 170, 170)
                n_noev += 1
            else:
                tag, col = "DEFECT", (60, 60, 255)
                n_def += 1

            cv2.rectangle(heat, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 1)
            label = f"#{i} {dmax:.1f}px {tag}"
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            # 標籤靠邊時往回收，否則會被畫布切一半、看不出是哪個 tag
            lx = int(np.clip(x - 2, 8, max(8, heat.shape[1] - tw - 10)))
            ly = y - 8 if y > 26 else min(y + h + 20, heat.shape[0] - 6)
            _draw_label(heat, label, (lx, ly), 0.42, col, 1)

    vis = cv2.hconcat([heat, _deviation_colorbar(vmax, tol, heat.shape[0])])
    scope = "  magenta=ROI (only defects here count)" if diff.roi_arc is not None else ""
    header = _heatmap_header(
        vis.shape[1],
        f"deviation heatmap   tol={tol:.2f}px   max={float(depth.max()):.1f}px   "
        f"defect={n_def}  borderline={n_border}  no-evidence={n_noev}  "
        f"out-of-roi={n_out}{scope}")
    return cv2.vconcat([header, vis])


def save_deviation_heatmap(diff: MaskDiffResult, out_path: str,
                            vmax: float = None) -> str:
    """把偏差熱圖存檔 (見 build_deviation_heatmap)。"""
    vis = build_deviation_heatmap(diff, vmax=vmax)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    imwrite_unicode(out_path, vis)
    return out_path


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
    max_defect_depth_px: float = 0.0   # 最深的缺陷 (最直觀的單一指標)
    noise_sigma_px: float = 0.0        # 推估雜訊標準差
    threshold_px: float = 0.0          # 實際使用的判定門檻
    length_ratio_percent: float = 0.0  # 缺陷弧長 / ROI 弧長，輔助參考


def compute_loss_percent(defect: DefectResult, cfg: EvaluationConfig = None) -> LossResult:
    """
    "contour_area" (預設): loss% = 缺損面積 / 標準品輪廓總面積 * 100
        分母是實際量到的幾何面積，沒有任何假設常數，
        意義是「這片刀比標準品少了百分之幾的材料」。
    "length":     loss% = 缺陷弧長 / ROI 弧長 * 100
    "depth_band": loss% = 缺損面積 / (ROI 弧長 * reference_depth_px) * 100  (舊版定義)
    """
    cfg = cfg or DEFAULT_CONFIG.evaluation

    roi_arclength = defect.roi_arclength_px
    defect_area = defect.total_defect_area_px2

    if cfg.method == "contour_area":
        reference_area = defect.golden_area_px2
    elif cfg.method == "depth_band":
        reference_area = roi_arclength * cfg.reference_depth_px
    elif cfg.method == "length":
        reference_area = defect.golden_area_px2
    else:
        raise ValueError(f"未知的 evaluation.method: {cfg.method}")

    if cfg.method == "length":
        denom = roi_arclength if roi_arclength > 1e-9 else 1.0
        loss_percent = 100.0 * defect.total_defect_arclength_px / denom
    else:
        denom = reference_area if reference_area > 1e-9 else 1.0
        loss_percent = 100.0 * defect_area / denom

    length_ratio = (100.0 * defect.total_defect_arclength_px /
                    (roi_arclength if roi_arclength > 1e-9 else 1.0))
    max_depth = max((s.max_deviation_px for s in defect.defect_segments), default=0.0)

    return LossResult(
        loss_percent=float(loss_percent), method=cfg.method,
        total_defect_area_px2=defect_area,
        total_defect_arclength_px=defect.total_defect_arclength_px,
        roi_arclength_px=roi_arclength, reference_area_px2=reference_area,
        n_defect_segments=len(defect.defect_segments),
        max_defect_depth_px=float(max_depth),
        noise_sigma_px=defect.noise_sigma_px,
        threshold_px=defect.threshold_px,
        length_ratio_percent=float(length_ratio),
    )


def _draw_label(img, text, org, scale, color, thick):
    """畫帶黑底的文字，確保在任何背景上都看得清楚。"""
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + bl + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def visualize_result(golden, sample, align_matrix: np.ndarray,
                      defect: DefectResult, loss: LossResult,
                      out_path: str = "output/result.png", title_prefix: str = "",
                      diff: "MaskDiffResult" = None):
    """
    直接在「待測樣品的原始照片」上把缺陷圈出來。

    這樣看得到缺陷實際長在刀片的哪個位置、缺口多大，
    比抽象的輪廓折線圖直觀得多。

    畫面內容:
      綠線  = 標準品輪廓 (已轉換到樣品座標系，代表「原本應該長這樣」)
      紅線  = 樣品實際輪廓
      紅圈  = 偵測到的缺陷，圈旁標註編號與最大深度
      右側  = 每個缺陷的放大圖
      左上  = 損耗% 等量測數值
    """
    vis = sample.image.copy()
    H, W = vis.shape[:2]
    inv = invert_affine(align_matrix)        # 標準品座標系 -> 樣品座標系

    # 依影像大小縮放線寬字級 (小圖也要縮小，否則字會蓋掉整張圖)
    s = float(np.clip(W / 1600.0, 0.45, 3.0))
    t_thin, t_bold = max(1, int(2 * s)), max(2, int(4 * s))

    # 標準品輪廓 (應有的形狀)
    g_in_sample = transform_points(
        np.asarray(golden.contour, dtype=np.float64), inv).astype(np.int32)
    cv2.polylines(vis, [g_in_sample.reshape(-1, 1, 2)], True, (0, 220, 0), t_thin, cv2.LINE_AA)
    # 樣品實際輪廓
    cv2.polylines(vis, [sample.contour_raw], True, (60, 60, 255), t_thin, cv2.LINE_AA)

    # --- 遮罩相減的結果: 直接把缺料區塊塗在照片上 ---
    # 這是最直觀的呈現 —— 紅色塗到哪裡，就是那裡的材料不見了。
    crops = []
    if diff is not None:
        T = np.array([[1.0, 0.0, diff.pad], [0.0, 1.0, diff.pad]])
        back = invert_affine(compose_affine(T, align_matrix))   # 補邊標準品 -> 樣品
        miss_s = cv2.warpAffine(diff.missing_mask, to_2x3(back), (W, H),
                                 flags=cv2.INTER_NEAREST) > 0
        extra_s = cv2.warpAffine(diff.extra_mask, to_2x3(back), (W, H),
                                  flags=cv2.INTER_NEAREST) > 0
        overlay = vis.copy()
        overlay[miss_s] = (0, 0, 255)
        overlay[extra_s] = (255, 140, 0)
        cv2.addWeighted(overlay, 0.45, vis, 0.55, 0, vis)

        for j, b in enumerate(diff.blobs, 1):
            if b.kind != "missing" or len(b.contour) < 3:
                continue
            cs = transform_points(b.contour, inv).astype(np.int32)
            cv2.polylines(vis, [cs.reshape(-1, 1, 2)], True, (0, 255, 255),
                          max(2, int(2 * s)), cv2.LINE_AA)
            cx, cy = cs.mean(axis=0).astype(int)
            tag = "CRACK" if b.category == "crack_or_hole" else "CHIP"
            _draw_label(vis, f"D{j} {tag} {b.area_px2:.0f}px2 w{b.max_thickness_px:.0f}",
                        (int(cx), int(cy)), 0.75 * s, (0, 255, 255), max(2, int(2 * s)))

            # 放大圖
            x0, y0 = cs[:, 0].min(), cs[:, 1].min()
            x1, y1 = cs[:, 0].max(), cs[:, 1].max()
            pad = int(max(40 * s, 0.6 * max(x1 - x0, y1 - y0)))
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
            if x1 - x0 > 10 and y1 - y0 > 10:
                crop = vis[y0:y1, x0:x1].copy()
                crops.append((f"D{j}", f"{tag} {b.area_px2:.0f}px2", crop))

    # --- 把每個沿輪廓量到的缺陷圈起來 ---
    for i, seg in enumerate(defect.defect_segments, 1):
        pts_g = defect.golden_roi_pts[seg.local_start:seg.local_end + 1]
        pts_s = transform_points(pts_g, inv)
        cx, cy = pts_s.mean(axis=0)
        # 圈的半徑涵蓋整個缺陷區段，並留一點餘裕
        r = int(max(np.linalg.norm(pts_s - [cx, cy], axis=1).max() * 1.5, 30 * s))
        cx, cy = int(cx), int(cy)
        cv2.circle(vis, (cx, cy), r, (0, 0, 255), t_bold, cv2.LINE_AA)
        _draw_label(vis, f"#{i}  {seg.max_deviation_px:.0f}px",
                    (cx + r + int(8 * s), cy), 0.9 * s, (0, 0, 255), max(2, int(2 * s)))

        # 取缺陷附近的小塊，等一下放右邊當放大圖
        pad = int(r * 1.8)
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(W, cx + pad), min(H, cy + pad)
        if x1 - x0 > 10 and y1 - y0 > 10:
            crops.append((f"#{i}", f"depth {seg.max_deviation_px:.0f}px",
                          vis[y0:y1, x0:x1].copy()))

    # --- 左上角數值 ---
    n_diff = len(diff.missing_blobs) if diff is not None else 0
    ng = bool(defect.defect_segments) or n_diff > 0
    untrusted = diff is not None and not diff.trusted
    verdict = "UNRELIABLE" if untrusted else ("NG" if ng else "OK")
    vcol = (0, 165, 255) if untrusted else ((0, 0, 255) if ng else (0, 200, 0))
    headline = (diff.area_loss_percent if diff is not None else loss.loss_percent)
    y = int(60 * s)
    _draw_label(vis, f"{title_prefix}{verdict}   Loss = {headline:.2f}%",
                (int(20 * s), y), 1.5 * s, vcol, max(3, int(3 * s)))

    lines = []
    if diff is not None:
        n_crack = sum(1 for b in diff.missing_blobs if b.category == "crack_or_hole")
        lines += [
            f"[mask diff] missing : {diff.missing_area_px2:.0f} px^2 "
            f"({diff.area_loss_percent:.2f}%)",
            f"[mask diff] regions : {n_diff}  (chip {n_diff - n_crack} / crack {n_crack})",
            f"[mask diff] max width: {diff.max_thickness_px:.1f} px   "
            f"tol {diff.tolerance_px:.1f} px",
            f"[mask diff] extra   : {diff.extra_area_px2:.0f} px^2",
        ]
    lines += [
        f"[contour] loss      : {loss.loss_percent:.2f}%  ({loss.method})",
        f"[contour] max depth : {loss.max_defect_depth_px:.1f} px",
        f"[contour] segments  : {loss.n_defect_segments}   "
        f"thr {loss.threshold_px:.1f} px (noise {loss.noise_sigma_px:.1f})",
    ]
    if untrusted:
        # 這行必須用 ASCII: OpenCV 內建字型畫不出中文，會變成一排問號
        lines.insert(0, f"!! SHAPES NOT ALIGNED ({diff.residual_px:.1f} > "
                        f"{diff.trust_limit_px:.1f} px) - NUMBERS BELOW ARE NOT RELIABLE !!")
    for i_l, line in enumerate(lines):
        y += int(46 * s)
        col = (0, 165, 255) if (untrusted and i_l == 0) else (255, 255, 255)
        _draw_label(vis, line, (int(20 * s), y), 0.9 * s, col, max(2, int(2 * s)))

    # --- 右側放大圖 ---
    if crops:
        panel_w = int(W * 0.28)
        cell = panel_w
        panel = np.full((H, panel_w, 3), 35, np.uint8)
        n_show = min(len(crops), max(1, H // cell))
        for k in range(n_show):
            tag, sub, crop = crops[k]
            ch, cw = crop.shape[:2]
            sc = cell / max(ch, cw)
            small = cv2.resize(crop, (max(1, int(cw * sc)), max(1, int(ch * sc))))
            yy = k * cell
            hh = min(small.shape[0], H - yy)
            if hh <= 0:
                break
            panel[yy:yy + hh, :small.shape[1]] = small[:hh]
            _draw_label(panel, f"{tag} {sub}",
                        (10, yy + int(34 * s)), 0.8 * s, (0, 200, 255), max(2, int(2 * s)))
        vis = np.hstack([vis, panel])

    imwrite_unicode(out_path, vis)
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
    is_ultralytics = not hasattr(predictor, "predict")
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            x, y = int(i / (n + 1) * w), int(j / (n + 1) * h)
            try:
                if is_ultralytics:
                    results = predictor(image, points=[[[float(x), float(y)]]], labels=[[1]], verbose=False)
                    if len(results) > 0 and results[0].masks is not None:
                        masks_data = results[0].masks.data.cpu().numpy()
                        if results[0].boxes is not None and results[0].boxes.conf is not None:
                            scores_data = results[0].boxes.conf.cpu().numpy()
                        else:
                            scores_data = [1.0] * len(masks_data)
                    else:
                        continue
                else:
                    masks_data, scores_data, _ = predictor.predict(
                        point_coords=np.array([[x, y]]),
                        point_labels=np.array([1]),
                        multimask_output=True,
                    )
            except Exception:
                continue
            for m, sc in zip(masks_data, scores_data):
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
                    golden_result=None, sample_result=None, use_cache: bool = True):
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

    import segment_cache

    gkey = segment_cache.make_key(
        golden_path, segmenter,
        extra=f"click={tuple(np.round(golden_click, 1)) if golden_click is not None else None}")

    def _cache_get(path, key, label):
        """快取命中就直接用，省掉整趟分割 (標準品尤其划算，它根本不會變)。"""
        if not use_cache:
            return None
        hit = segment_cache.load(key, path)
        if hit is not None:
            print(f"[Cache] {label} {os.path.basename(path)}: 沿用快取的邊框 "
                  f"(輪廓點數={len(hit.contour)}, key={key[:8]})，未重新分割")
        return hit

    def _cache_put(path, key, result, label):
        if use_cache and result is not None and not getattr(result, "from_cache", False):
            if segment_cache.save(key, result, path, segmenter, note=label):
                print(f"[Cache] {label} {os.path.basename(path)}: 邊框已存入快取 "
                      f"(key={key[:8]})")

    # 呼叫端 (GUI) 直接給了結果 -> 不重算，但仍寫入快取讓下次/CLI 可以直接用
    if golden_result is not None:
        _cache_put(golden_path, gkey, golden_result, "golden")

    skey_extra = f"click={tuple(np.round(sample_click, 1)) if sample_click is not None else None}|g={gkey}"
    skey = segment_cache.make_key(sample_path, segmenter, extra=skey_extra)
    if sample_result is not None:
        _cache_put(sample_path, skey, sample_result, "sample")

    if golden_result is not None and sample_result is not None:
        return golden_result, sample_result

    if golden_result is None:
        golden_result = _cache_get(golden_path, gkey, "golden")
    if sample_result is None:
        sample_result = _cache_get(sample_path, skey, "sample")
    if golden_result is not None and sample_result is not None:
        return golden_result, sample_result

    if segmenter == "threshold":
        g = golden_result or extract_contour(golden_path, cfg.preprocess)
        sm = sample_result or extract_contour(sample_path, cfg.preprocess)
        _cache_put(golden_path, gkey, g, "golden")
        _cache_put(sample_path, skey, sm, "sample")
        return g, sm

    if segmenter == "color":
        from color_segment import segment_ceramic
        g = golden_result or segment_ceramic(golden_path, scale=1.0)
        sm = sample_result or segment_ceramic(sample_path, scale=1.0)
        _cache_put(golden_path, gkey, g, "golden")
        _cache_put(sample_path, skey, sm, "sample")
        return g, sm

    if segmenter not in ("sam2", "sam2_ultralytics"):
        raise ValueError(f"未知的 segmenter: {segmenter} (可用: sam2 / sam2_ultralytics / color / threshold)")

    if golden_result is None and golden_click is None:
        raise ValueError(
            "使用 SAM2 分割時必須提供 --golden-click x,y (點在待測物體上的位置)。"
            "可以先用 gui.py 開圖點一下確認要點哪裡 (或直接用 GUI 跑完整流程)。"
        )

    from sam2_segment import load_image_bgr

    if segmenter == "sam2_ultralytics":
        from sam2_ultralytics import Sam2UltralyticsSegmenter
        seg = Sam2UltralyticsSegmenter()
        prefix = "SAM2 Ultralytics"
    else:
        from sam2_segment import get_shared_segmenter
        seg = get_shared_segmenter()
        prefix = "SAM2"

    print(f"[{prefix}] device={seg.device}, checkpoint={os.path.basename(seg.checkpoint)}")

    # --- 標準品: 依使用者點擊分割 ---
    if golden_result is not None:
        golden = golden_result
        print(f"[{prefix}] {os.path.basename(golden_path)}: 沿用既有分割結果 "
              f"(輪廓點數={len(golden.contour)})")
    else:
        seg.set_image(load_image_bgr(golden_path))
        golden = seg.segment_from_click(int(golden_click[0]), int(golden_click[1]))
        print(f"[{prefix}] {os.path.basename(golden_path)}: 點擊 "
              f"({int(golden_click[0])},{int(golden_click[1])}) -> "
              f"輪廓點數={len(golden.contour)}, score={golden.score:.4f}")

    # --- 樣品: 已有結果 > 指定座標 > 自動比對 ---
    if sample_result is not None:
        sample = sample_result
        print(f"[{prefix}] {os.path.basename(sample_path)}: 沿用既有分割結果 "
              f"(輪廓點數={len(sample.contour)})")
    else:
        seg.set_image(load_image_bgr(sample_path))
        if sample_click is not None:
            sample = seg.segment_from_click(int(sample_click[0]), int(sample_click[1]))
            print(f"[{prefix}] {os.path.basename(sample_path)}: 點擊 "
                  f"({int(sample_click[0])},{int(sample_click[1])}) -> "
                  f"輪廓點數={len(sample.contour)}, score={sample.score:.4f}")
        else:
            print(f"[{prefix}] {os.path.basename(sample_path)}: 未指定點擊座標，自動比對中...")
            sample, residual, n_cand = auto_find_matching_object(
                seg, golden, cfg.auto_match, progress=lambda m: print(f"[AutoMatch] {m}"))
            print(f"[{prefix}] {os.path.basename(sample_path)}: 自動比對成功 "
                  f"(從 {n_cand} 個候選中選出, 對齊殘差 {residual:.2f}px) -> "
                  f"輪廓點數={len(sample.contour)}")

    _cache_put(golden_path, gkey, golden, "golden")
    _cache_put(sample_path, skey, sample, "sample")
    return golden, sample


def run_pipeline(golden_path: str, sample_path: str, roi_path: str = None,
                  roi_rect=None, method: str = "auto", out_path: str = "output/result.png",
                  cfg: Config = None, title_prefix: str = "",
                  segmenter: str = "sam2", golden_click=None, sample_click=None,
                  golden_result=None, sample_result=None, use_cache: bool = True,
                  results_out: dict = None):
    """
    一次跑完分割 -> ROI -> 對齊 -> 缺陷偵測 -> 損耗% -> 視覺化。

    golden_result / sample_result: 已算好的分割結果，給了就不重算
    (GUI 會用這個把畫面上確認過的輪廓直接帶進來，見 segment_images 說明)。

    results_out: 給一個空 dict 進來，會被填入這次實際使用的中間物件
    (golden/sample 分割結果、對齊矩陣、殘差)。summary 只回傳可序列化的數字，
    但呼叫端 (例如要另外產生完整報告存檔) 有時需要原始物件本身，
    用這個參數帶出去，不影響 summary 仍然是乾淨的 JSON。
    """
    cfg = cfg or DEFAULT_CONFIG

    golden, sample = segment_images(
        golden_path, sample_path, segmenter=segmenter,
        golden_click=golden_click, sample_click=sample_click, cfg=cfg,
        golden_result=golden_result, sample_result=sample_result,
        use_cache=use_cache,
    )
    if results_out is not None:
        results_out["golden"] = golden
        results_out["sample"] = sample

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

    if results_out is not None:
        results_out["roi"] = roi

    # --- 對齊 (同時跑 ORB+RANSAC 與 PCA+ICP，自動比較挑選較穩定者) ---
    best_align, all_align = compare_and_align(
        sample.gray, golden.gray, sample.mask, golden.mask,
        sample.contour, golden.contour, cfg.alignment, method=method,
    )
    print(f"[Alignment] 採用方法: {best_align.method}, 殘差: {best_align.residual:.3f}px")
    for k, v in all_align.items():
        status = "OK" if v.success else "FAILED"
        print(f"  - {k}: {status}, residual={v.residual:.3f}, details={v.details}")

    # --- 穩健化: 剔除缺角區再重估轉換，避免缺角把對齊拉歪 ---
    refined_M, refined_res = refine_alignment_excluding_defects(
        sample.contour, golden.contour, best_align.matrix, cfg.alignment)
    if refined_res < best_align.residual - 1e-6:
        print(f"[Alignment] 剔除缺陷區後重新對齊: {best_align.residual:.3f} -> {refined_res:.3f}px")
    align_matrix, align_residual = refined_M, min(refined_res, best_align.residual)
    if refined_res > best_align.residual:
        align_matrix = best_align.matrix

    sample_contour_aligned = transform_points(sample.contour, align_matrix)

    if results_out is not None:
        results_out["align_matrix"] = align_matrix
        results_out["align_residual"] = align_residual

    # --- 對位誤差改用不受缺陷汙染的分位數估計 ---
    # ICP/ORB 回報的殘差會被缺陷本身拉高 (樣品輪廓鑽進裂痕的那段沒有對應點)，
    # 拿它當偵測門檻會導致「缺陷越大越測不到」。詳見 robust_boundary_residual。
    robust_res = robust_boundary_residual(golden, sample, align_matrix)
    print(f"[Alignment] 對位誤差 (p90, 不受缺陷影響): {robust_res:.3f}px "
          f"(輪廓平均殘差 {align_residual:.3f}px)")

    # --- 缺陷偵測 (幾何比對) + 損耗% (比對結果彙整) ---
    defect = detect_defects(golden.contour, sample_contour_aligned, roi, cfg.defect,
                             alignment_residual_px=robust_res)
    loss = compute_loss_percent(defect, cfg.evaluation)
    print(f"[Defect] 雜訊sigma={defect.noise_sigma_px:.2f}px -> 判定門檻={defect.threshold_px:.2f}px, "
          f"找到 {len(defect.defect_segments)} 個缺陷區段")

    # --- 遮罩相減 (兩個對齊好的形狀直接相減，抓內部裂痕與 ROI 外的缺陷) ---
    diff = None
    diff_path = None
    if cfg.mask_diff.enabled:
        # 有帶 ROI 進來 (拖曳框選 / 讀取既有 roi.json) 就代表使用者只想看那段刃口，
        # 範圍外的差異不列入 verdict。被排除的部分仍會完整畫在 heatmap 上並標成
        # OUT-OF-ROI，不會靜悄悄消失。
        mask_diff_cfg = cfg.mask_diff
        if roi is not None and not mask_diff_cfg.restrict_to_roi:
            mask_diff_cfg = _dc_replace(mask_diff_cfg, restrict_to_roi=True)
        diff = detect_defects_by_mask_diff(
            golden, sample, align_matrix, roi=roi, cfg=mask_diff_cfg,
            alignment_residual_px=robust_res)
        n_crack = sum(1 for b in diff.missing_blobs if b.category == "crack_or_hole")
        print(f"[MaskDiff] 容差={diff.tolerance_px:.2f}px -> 缺料 {diff.missing_area_px2:.0f}px^2 "
              f"({diff.area_loss_percent:.2f}%), {len(diff.missing_blobs)} 個區塊 "
              f"(缺角 {len(diff.missing_blobs) - n_crack} / 裂痕或孔洞 {n_crack}), "
              f"多料 {diff.extra_area_px2:.0f}px^2"
              + (f", 另有 {len(diff.borderline_blobs)} 塊疑似對位誤差已排除"
                 f" ({diff.borderline_area_px2:.0f}px^2)" if diff.borderline_blobs else "")
              + (f", {len(diff.no_evidence_blobs)} 塊孔洞沒有影像證據已排除"
                 f" ({diff.no_evidence_area_px2:.0f}px^2)" if diff.no_evidence_blobs else "")
              + (f", {len(diff.out_of_scope_blobs)} 塊在偵測範圍外已排除"
                 f" ({diff.out_of_scope_area_px2:.0f}px^2)" if diff.out_of_scope_blobs else ""))
        for j, b in enumerate(diff.missing_blobs, 1):
            print(f"  - D{j}: {b.category}, 面積={b.area_px2:.0f}px^2, "
                  f"最粗={b.max_thickness_px:.1f}px, 長={b.length_px:.0f}px, "
                  f"{'在ROI內' if b.in_roi else 'ROI外'}")
        if not diff.trusted:
            print(f"[MaskDiff] *** 警告: 對位誤差 {diff.residual_px:.1f}px 超過可信上限 "
                  f"{diff.trust_limit_px:.1f}px ***\n"
                  f"           兩個形狀沒有真的對上，上面的缺陷與損耗% 不可信 —— "
                  f"整圈邊界的錯位會被當成缺陷。\n"
                  f"           請確認: (1) 兩張圖分割到的是同一個物體且沒有被治具遮住不同部分, "
                  f"(2) 拍攝角度/距離不要差太多。")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    visualize_result(golden, sample, align_matrix, defect, loss,
                      out_path=out_path, title_prefix=title_prefix, diff=diff)
    heatmap_path = None
    if diff is not None:
        diff_path = os.path.splitext(out_path)[0] + "_diff.png"
        save_diff_debug_image(diff, diff_path)
        # 熱圖不受任何門檻影響，是「回報 OK 但肉眼有瑕疵」時第一個該看的圖
        heatmap_path = os.path.splitext(out_path)[0] + "_heatmap.png"
        save_deviation_heatmap(diff, heatmap_path)

    summary = {
        "golden_path": golden_path,
        "sample_path": sample_path,
        "alignment_method": best_align.method,
        "alignment_residual_px": align_residual,
        # 不受缺陷汙染的對位誤差，判斷「兩張圖有沒有真的對上」要看這個
        "robust_residual_px": robust_res,
        "loss_percent": loss.loss_percent,
        "loss_method": loss.method,
        "max_defect_depth_px": loss.max_defect_depth_px,
        "noise_sigma_px": loss.noise_sigma_px,
        "threshold_px": loss.threshold_px,
        "n_defect_segments": loss.n_defect_segments,
        "total_defect_area_px2": loss.total_defect_area_px2,
        "total_defect_arclength_px": loss.total_defect_arclength_px,
        "length_ratio_percent": loss.length_ratio_percent,
        "roi_arclength_px": loss.roi_arclength_px,
        "golden_area_px2": defect.golden_area_px2,
        "visualization": out_path,
    }

    if diff is not None:
        n_crack = sum(1 for b in diff.missing_blobs if b.category == "crack_or_hole")
        summary.update({
            # 遮罩相減 = 直接量到的「少了多少材料」，是現在的主要判定依據
            "diff_area_loss_percent": diff.area_loss_percent,
            "diff_missing_area_px2": diff.missing_area_px2,
            "diff_extra_area_px2": diff.extra_area_px2,
            "diff_n_regions": len(diff.missing_blobs),
            "diff_n_cracks": n_crack,
            "diff_n_chips": len(diff.missing_blobs) - n_crack,
            "diff_max_width_px": diff.max_thickness_px,
            "diff_tolerance_px": diff.tolerance_px,
            "diff_regions": [
                {"id": f"D{j}", "category": b.category, "area_px2": b.area_px2,
                 "max_width_px": b.max_thickness_px, "length_px": b.length_px,
                 "in_roi": b.in_roi, "bbox": list(b.bbox)}
                for j, b in enumerate(diff.missing_blobs, 1)
            ],
            "diff_visualization": diff_path,
            "heatmap_visualization": heatmap_path,
            "diff_n_borderline": len(diff.borderline_blobs),
            "diff_borderline_area_px2": diff.borderline_area_px2,
            "diff_n_no_evidence": len(diff.no_evidence_blobs),
            "diff_no_evidence_area_px2": diff.no_evidence_area_px2,
            "diff_trusted": diff.trusted,
            "diff_trust_limit_px": diff.trust_limit_px,
        })
    if diff is not None and not diff.trusted:
        # 沒對上就不要硬給判定，那只會讓人相信一個錯的數字
        summary["verdict"] = "UNRELIABLE"
    else:
        summary["verdict"] = "NG" if (defect.defect_segments or
                                       (diff is not None and diff.missing_blobs)) else "OK"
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
    parser.add_argument("--segmenter", choices=["sam2", "sam2_ultralytics", "color", "threshold"], default="sam2",
                         help="分割方式: sam2 (預設) / sam2_ultralytics (Ultralytics) / color (彩色) / threshold (灰階)")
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
    parser.add_argument("--no-cache", action="store_true",
                         help="不使用分割快取，強制重新分割 (換了分割參數時用)")
    parser.add_argument("--clear-cache", action="store_true",
                         help="清空分割快取後結束")
    parser.add_argument("--cache-info", action="store_true",
                         help="列出目前快取的邊框資訊後結束")
    parser.add_argument("--no-mask-diff", action="store_true",
                         help="關閉遮罩相減偵測 (只用沿輪廓的法向量掃描)")
    args = parser.parse_args()

    import segment_cache
    if args.clear_cache:
        print(f"[Cache] 已刪除 {segment_cache.clear()} 個快取檔 ({segment_cache.CACHE_DIR})")
        return
    if args.cache_info:
        rows = segment_cache.entries()
        print(f"[Cache] {segment_cache.CACHE_DIR}: {len(rows)} 筆")
        for r in rows:
            print(f"  {r['key'][:8]}  {r.get('segmenter','?'):16s} "
                  f"pts={r.get('n_contour_points',0):6d} "
                  f"area={r.get('mask_area_px2',0):9d}  {r.get('saved_at','')}  "
                  f"{r.get('image_path','')}")
        return

    cfg = Config()
    if args.no_mask_diff:
        cfg.mask_diff.enabled = False

    summary = run_pipeline(
        args.golden, args.sample, roi_path=args.roi, roi_rect=args.roi_rect,
        method=args.method, out_path=args.out, segmenter=args.segmenter,
        golden_click=args.golden_click, sample_click=args.sample_click,
        cfg=cfg, use_cache=not args.no_cache,
    )

    print("\n=== 結果摘要 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
