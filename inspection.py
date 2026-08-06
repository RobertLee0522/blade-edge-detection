"""
標準品建檔 + 單張瑕疵品檢測 + 結果存檔。

流程分成兩段，因為標準品是固定的，沒理由每次檢測都重做一次:

  1. 建檔 (只做一次)
         python inspection.py register test_data/S__119955465_0.jpg --name default
     把標準品的邊緣型態 (遮罩 + 輪廓 + 面積 + 尺度) 存進 golden_profiles/<name>/。

  2. 檢測 (每片瑕疵品做一次)
         python inspection.py inspect test_data/S__119955466_0.jpg
     載入標準品檔 -> 分割樣品 -> 對齊 -> 兩張遮罩相減 -> 算出缺陷位置與大小
     -> 把「所有」資訊以樣品影像檔名存成一個資料夾。

輸出一律放在 output/results/<樣品檔名>/，每個檔案都以樣品檔名開頭，
包含一份純文字報告 (<檔名>_report.txt) —— 那份報告刻意寫成可以直接讀懂的形式，
方便人 (或 AI) 判斷這次辨識到底好不好、該往哪裡修。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field, asdict, replace as _dc_replace
from typing import List, Optional

import cv2
import numpy as np

import main as core
import edge_scan
import segment_cache

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_profiles")
RESULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "results")

DEFAULT_SCALE = 0.25          # 4032x3024 原圖直接跑 ICP 太慢，1/4 已足夠解析缺角
DEFAULT_SEGMENTER = "sam2"    # 彩色門檻會被陰影啃掉邊界，改用 SAM2 (見 README)


# =============================================================================
# 分割 (共用)
# =============================================================================

def rough_object_mask(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    用 LAB b* 暖色門檻粗略框出陶瓷片在哪。

    這個粗遮罩只拿來「定位」，不拿來當結果 —— 它的邊界會被陰影啃掉幾個 px
    (那正是改用 SAM2 的原因)，但「物體大致在哪、大概多大」非常可靠。
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
    warmth = lab[:, :, 2].astype(np.int16) - 128
    rough = ((warmth >= 4) * 255).astype(np.uint8)
    rough = cv2.medianBlur(rough, 9)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, k, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(rough, 8)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest) * 255).astype(np.uint8)


def auto_prompt_point(image_bgr: np.ndarray, rough: np.ndarray = None) -> tuple:
    """
    自動決定 SAM2 的提示點，不必人工點擊。

    取粗遮罩距離轉換的最大值點 = 「離背景最遠的地方」，保證落在物體正中央的
    實心處，不會壓到邊緣或內凹處。這樣就達成「只要載入照片就好」。
    """
    rough = rough_object_mask(image_bgr) if rough is None else rough
    if rough is None:
        h, w = image_bgr.shape[:2]
        return (w // 2, h // 2)
    dt = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return (int(x), int(y))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def _pick_whole_object(seg, result, rough: Optional[np.ndarray]):
    """
    從 SAM2 的候選 mask 裡挑出「整個物體」那一個。

    為什麼需要這一步: 單一提示點對 SAM2 來說是有歧義的 —— 同一個點可以解讀成
    「這個小凸點」「這一段」或「整片陶瓷」，所以它一次給 3 個不同粒度的候選。
    預設挑自評分數最高者，實測會挑到只有 684px^2 的小碎塊 (整片是 120 萬 px^2)，
    後面整條流程就全錯了。

    這裡改用粗遮罩來裁決: 我們本來就知道物體大概在哪、大概多大，
    挑與粗遮罩 IoU 最高的候選，就穩定地拿到整片。
    """
    cands = getattr(result, "all_masks", None)
    if not cands or rough is None:
        return result
    best, best_iou = None, -1.0
    for m, s in cands:
        v = _iou(m, rough)
        if v > best_iou:
            best, best_iou, best_score = m, v, s
    if best is None or _iou(result.mask, rough) >= best_iou:
        return result
    print(f"[SAM2] 候選 mask 改挑與粗遮罩最相符者 (IoU={best_iou:.3f})，"
          f"原本自評分數最高的那個只有 "
          f"{int(np.count_nonzero(result.mask))}px^2")
    return seg.result_from_mask(best, float(best_score))


def _segment_sam2(image_path: str, segmenter: str, scale: float, click=None):
    """
    用 SAM2 分割，然後縮到工作解析度。

    為什麼在全解析度分割再縮小，而不是縮小後再分割: SAM2 內部固定跑 1024x1024，
    給它原圖它的邊界精度大約是 ±2~4 個原圖像素，縮到 0.25x 之後只剩 ±1px 以內；
    先縮小反而是把資訊丟掉之後才餵給模型。
    """
    from sam2_segment import load_image_bgr

    image = load_image_bgr(image_path)
    rough = rough_object_mask(image)
    if click is None:
        click = auto_prompt_point(image, rough)
        print(f"[SAM2] 自動提示點 {click} (取暖色粗遮罩的最內部點，未使用人工點擊)")

    if segmenter == "sam2_ultralytics":
        from sam2_ultralytics import Sam2UltralyticsSegmenter
        seg = Sam2UltralyticsSegmenter()
    else:
        from sam2_segment import get_shared_segmenter
        seg = get_shared_segmenter()

    seg.set_image(image)
    result = seg.segment_from_click(int(click[0]), int(click[1]))
    result = _pick_whole_object(seg, result, rough)
    print(f"[SAM2] {os.path.basename(image_path)}: score={result.score:.4f}, "
          f"遮罩面積={int(np.count_nonzero(result.mask))}px^2 (全解析度)")

    if rough is not None:
        iou = _iou(result.mask, rough)
        if iou < 0.5:
            print(f"[SAM2] *** 警告: 分割結果與粗定位遮罩只有 IoU={iou:.3f} ***\n"
                  f"       SAM2 可能沒抓到整片陶瓷，請看分割預覽圖確認，"
                  f"必要時用 --click x,y 手動指定點在物體上的位置。")

    return downscale_result(result, scale, source_label=image_path)


def downscale_result(result, scale: float, source_label: str = ""):
    """
    把分割結果縮小到工作解析度。

    為什麼一定要縮小才能拿去做對齊: main.DEFAULT_CONFIG.alignment 裡的門檻
    (icp_outlier_reject_distance=60px、ransac_reproj_threshold=5px 等) 都是
    針對~750~1000px 寬的工作影像調的絕對像素值。手機照片動輒 3000~4000px 寬，
    直接在全解析度下跑 ICP，這些門檻形同虛設 —— 60px 的外點剔除距離在
    4000px 寬的影像上根本篩不掉任何東西，實測會讓對齊完全跑偏
    (p90 從 2px 惡化到 135px)。SAM2 分割要在全解析度做才準，
    但算完之後、要拿去對齊比對之前，一定要縮小。
    """
    if scale == 1.0:
        return result

    img = cv2.resize(result.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(result.mask, (img.shape[1], img.shape[0]),
                       interpolation=cv2.INTER_AREA)
    mask = ((mask > 127) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise RuntimeError(f"{source_label}: 縮到 {scale}x 之後遮罩空了，請調高 scale")
    c = max(cnts, key=cv2.contourArea)
    return segment_cache.CachedSegmentResult(
        image=img, gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask=mask,
        contour=c.reshape(-1, 2).astype(np.float64), contour_raw=c,
        score=float(getattr(result, "score", 0.0)), from_cache=False)


def auto_geometry_scale(result, max_dim: float = 1100.0) -> float:
    """依影像最長邊算出合適的幾何工作解析度縮放倍率，封頂在 1.0 (不放大)。"""
    h, w = result.mask.shape[:2]
    return float(min(1.0, max_dim / max(h, w)))


def segment_one(image_path: str, segmenter: str = DEFAULT_SEGMENTER,
                 scale: float = DEFAULT_SCALE, click=None, use_cache: bool = True):
    """分割單張影像，回傳與 main.PreprocessResult 相容的結果。"""
    key = segment_cache.make_key(
        image_path, f"{segmenter}@{scale}",
        extra=f"click={tuple(np.round(click, 1)) if click is not None else None}")
    if use_cache:
        # 快取鍵已含 scale，存回來的遮罩就是工作解析度，segment_cache.load
        # 會把原圖縮到同尺寸，直接拿來用即可。
        hit = segment_cache.load(key, image_path)
        if hit is not None:
            return hit

    if segmenter == "color":
        from color_segment import segment_ceramic
        result = segment_ceramic(image_path, scale=scale)
    elif segmenter == "threshold":
        img = core.imread_unicode(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"無法讀取影像: {image_path}")
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        result = core.extract_contour(img)
    elif segmenter in ("sam2", "sam2_ultralytics"):
        result = _segment_sam2(image_path, segmenter, scale, click)
    else:
        raise ValueError(f"未知的 segmenter: {segmenter}")

    if use_cache:
        segment_cache.save(key, result, image_path, f"{segmenter}@{scale}")
    return result


# =============================================================================
# 標準品建檔
# =============================================================================

@dataclass
class GoldenProfile:
    """一個建好檔的標準品: 邊緣型態 + 建檔當時的所有設定。"""
    name: str
    source_image: str
    segmenter: str
    scale: float
    mask_area_px2: float
    n_contour_points: int
    image_size: List[int]              # 工作解析度下的 (w, h)
    bbox: List[int]                    # 物體邊界框 (x, y, w, h)
    created_at: str
    roi_rect: Optional[List[float]] = None
    note: str = ""

    # 執行期才載入 (不寫進 json)
    result: object = field(default=None, repr=False, compare=False)
    # 偵測範圍限制 (例如「只看某一段斜面」)。存在獨立的 roi.json，
    # 不是每個標準品都需要 —— 沒設定就是 None，代表整個輪廓都納入偵測
    # (遮罩相減預設的行為: 連 ROI 外的缺陷也一起抓)。
    roi: object = field(default=None, repr=False, compare=False)

    def to_dict(self):
        d = asdict(self)
        d.pop("result", None)
        d.pop("roi", None)
        return d


def _profile_paths(name: str):
    d = os.path.join(PROFILE_DIR, name)
    return d, os.path.join(d, "profile.json"), os.path.join(d, "mask.png"), \
        os.path.join(d, "contour.npy"), os.path.join(d, "preview.png")


def _roi_path(name: str) -> str:
    return os.path.join(PROFILE_DIR, name, "roi.json")


def save_roi_for_golden(name: str, roi: "core.RoiDefinition") -> str:
    """把偵測範圍 (ROI) 掛到某個標準品檔上。之後這個標準品的所有檢測都只看這段輪廓。"""
    p = _roi_path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    roi.to_json(p)
    return p


def load_roi_for_golden(name: str) -> Optional["core.RoiDefinition"]:
    p = _roi_path(name)
    if not os.path.exists(p):
        return None
    return core.RoiDefinition.from_json(p)


def clear_roi_for_golden(name: str) -> bool:
    p = _roi_path(name)
    if os.path.exists(p):
        os.remove(p)
        return True
    return False


def build_roi_from_labeled_range(profile: GoldenProfile, start: int, end: int,
                                  label_n: int = 400,
                                  n_points: int = None) -> "core.RoiDefinition":
    """
    把「輪廓標號圖」上使用者指出的索引範圍 (0~label_n-1) 轉成真正比對時用的
    RoiDefinition (n_points=2000 的等弧長座標)。

    為什麼不能直接乘比例: label_n 與 n_points 各自呼叫 canonical_resample 時，
    「index 0 該對齊到哪個實體點」的判定 (角度最接近 0 的點) 在離散取樣下可能
    差 1~2 個點。這裡改用最近點比對: 在 label_n 空間裡選出的實體座標，
    到 n_points 空間裡找最近的索引，兩邊的物理位置才會真正對上，
    不會因為取樣密度不同而picking錯地方。
    """
    n_points = n_points or core.DEFAULT_CONFIG.resample.n_points
    contour = profile.result.contour
    resampled_fine, centroid = core.canonical_resample(contour, n_points)
    resampled_label, _ = core.canonical_resample(contour, label_n, centroid=centroid)

    def _nearest(idx_label):
        p = resampled_label[idx_label % label_n]
        d = np.linalg.norm(resampled_fine - p, axis=1)
        return int(np.argmin(d))

    start_idx = _nearest(start)
    end_idx = _nearest(end)

    indices = core.roi_index_slice(n_points, start_idx, end_idx)
    pts = resampled_fine[indices]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)

    return core.RoiDefinition(
        n_points=n_points, start_idx=start_idx, end_idx=end_idx,
        rect=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
        image_size=list(profile.image_size),
    )


def render_roi_preview(profile: GoldenProfile, roi: "core.RoiDefinition") -> np.ndarray:
    """把選定的 ROI 弧段疊在標準品照片上，用來確認選對範圍。"""
    result = profile.result
    resampled, _ = core.canonical_resample(result.contour, roi.n_points)
    indices = core.roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)

    vis = result.image.copy()
    W = vis.shape[1]
    s = float(np.clip(W / 1600.0, 0.6, 3.0))
    full = resampled.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [full], True, (0, 160, 0), max(1, int(1.5 * s)), cv2.LINE_AA)

    roi_pts = resampled[indices].astype(np.int32)
    cv2.polylines(vis, [roi_pts.reshape(-1, 1, 2)], False, (0, 0, 255), max(2, int(4 * s)), cv2.LINE_AA)
    for p, tag in ((roi_pts[0], "START"), (roi_pts[-1], "END")):
        cv2.circle(vis, tuple(p), max(3, int(6 * s)), (0, 0, 255), -1, cv2.LINE_AA)
        core._draw_label(vis, tag, tuple(p + [10, 0]), 0.6 * s, (0, 0, 255), max(2, int(2 * s)))

    # 這行必須用 ASCII: OpenCV 內建字型畫不出中文，會變成一排問號
    core._draw_label(
        vis, f"ROI: index {roi.start_idx}-{roi.end_idx} / {roi.n_points}  "
             f"(red = detection scope, only this arc is judged)",
        (int(16 * s), int(40 * s)), 0.7 * s, (0, 0, 255), max(2, int(2 * s)))
    return vis


def register_golden(image_path: str, name: str = "default",
                     segmenter: str = DEFAULT_SEGMENTER, scale: float = DEFAULT_SCALE,
                     click=None, roi_rect=None, note: str = "",
                     use_cache: bool = True) -> GoldenProfile:
    """把一張乾淨的標準品照片建成檔案，記錄它的邊緣型態。"""
    result = segment_one(image_path, segmenter, scale, click, use_cache)
    h, w = result.mask.shape[:2]
    x, y, bw, bh = cv2.boundingRect(result.contour_raw)

    profile = GoldenProfile(
        name=name, source_image=os.path.abspath(image_path),
        segmenter=segmenter, scale=float(scale),
        mask_area_px2=float(np.count_nonzero(result.mask)),
        n_contour_points=int(len(result.contour)),
        image_size=[int(w), int(h)], bbox=[int(x), int(y), int(bw), int(bh)],
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        roi_rect=list(roi_rect) if roi_rect is not None else None,
        note=note, result=result,
    )

    return _write_profile(profile)


def _write_profile(profile: GoldenProfile) -> GoldenProfile:
    """把 GoldenProfile 落地到 golden_profiles/<name>/。"""
    result = profile.result
    w = result.mask.shape[1]
    d, pj, pm, pc, pp = _profile_paths(profile.name)
    os.makedirs(d, exist_ok=True)
    core.imwrite_unicode(pm, result.mask)
    np.save(pc, np.asarray(result.contour, dtype=np.float32))
    core.imwrite_unicode(pp, core.draw_contour_overlay(result.image, result.contour,
                                               thickness=max(2, w // 400)))
    with open(pj, "w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, ensure_ascii=False, indent=2)
    # 重新 register 同名標準品不該把之前設好的偵測範圍洗掉
    profile.roi = load_roi_for_golden(profile.name)
    return profile


def save_golden_from_result(result, source_image: str, name: str,
                             segmenter: str = DEFAULT_SEGMENTER, scale: float = None,
                             roi_rect=None, note: str = "") -> GoldenProfile:
    """
    用「已經算好並在畫面上確認過的分割結果」建標準品檔，不重新分割。

    GUI 一定要走這條而不是 register_golden: SAM2 的遮罩無法只靠點擊座標
    重現，重跑一次會得到不一樣的輪廓，使用者看到的綠線就跟實際存檔的
    輪廓對不上了 (同樣的理由見 gui 傳 golden_result 進 run_pipeline 的註解)。

    scale=None 會用「結果影像寬 / 原始照片寬」自己算出來。不要寫死 1.0——
    從既有標準品檔載入的結果已經是縮過的 (例如 0.25x)，標錯倍率會讓
    之後回推原始照片座標的缺陷位置整個偏掉。
    """
    if scale is None:
        scale = 1.0
        try:
            src = core.imread_unicode(source_image, cv2.IMREAD_COLOR)
            if src is not None and src.shape[1]:
                scale = result.mask.shape[1] / float(src.shape[1])
        except Exception:
            pass
    profile = _make_profile_from_result(name, source_image, result,
                                         segmenter=segmenter, scale=scale)
    profile.roi_rect = list(roi_rect) if roi_rect is not None else None
    profile.note = note
    return _write_profile(profile)


def delete_golden(name: str) -> bool:
    """刪掉一個標準品檔 (含它的 ROI)。回傳有沒有真的刪到東西。"""
    import shutil
    d = _profile_paths(name)[0]
    if not os.path.isdir(d):
        return False
    shutil.rmtree(d)
    return True


def load_golden(name: str = "default") -> GoldenProfile:
    """載入建好檔的標準品。影像本體從原檔重讀，遮罩/輪廓直接用存下來的。"""
    d, pj, pm, pc, _ = _profile_paths(name)
    if not os.path.exists(pj):
        avail = ", ".join(list_goldens()) or "(目前沒有任何標準品檔)"
        raise FileNotFoundError(
            f"找不到標準品檔 '{name}'。已建檔的有: {avail}\n"
            f"用 python inspection.py register <標準品照片> --name {name} 先建檔。")

    with open(pj, "r", encoding="utf-8") as f:
        data = json.load(f)

    mask = core.imread_unicode(pm, cv2.IMREAD_GRAYSCALE)
    contour = np.load(pc).astype(np.float64)

    image = core.imread_unicode(data["source_image"], cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"標準品原始照片不見了: {data['source_image']}\n"
            f"請把照片放回原位，或重新 register。")
    if data["scale"] != 1.0:
        image = cv2.resize(image, (mask.shape[1], mask.shape[0]),
                            interpolation=cv2.INTER_AREA)

    contour_raw = contour.reshape(-1, 1, 2).round().astype(np.int32)
    result = segment_cache.CachedSegmentResult(
        image=image, gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask=mask,
        contour=contour, contour_raw=contour_raw, score=1.0)

    data.pop("result", None)
    data.pop("roi", None)
    return GoldenProfile(result=result, roi=load_roi_for_golden(name), **data)


def list_goldens() -> List[str]:
    if not os.path.isdir(PROFILE_DIR):
        return []
    return sorted(n for n in os.listdir(PROFILE_DIR)
                  if os.path.exists(os.path.join(PROFILE_DIR, n, "profile.json")))


# =============================================================================
# 鏡射處理 (陶瓷片翻面拍，輪廓會變成鏡像)
# =============================================================================

def _mirror_result(r):
    """把一個分割結果左右鏡射，回傳新的結果物件。"""
    img = cv2.flip(r.image, 1)
    mask = cv2.flip(r.mask, 1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return segment_cache.CachedSegmentResult(
        image=img, gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask=mask,
        contour=c.reshape(-1, 2).astype(np.float64), contour_raw=c,
        score=getattr(r, "score", 0.0))


def align_to_golden(golden, sample, cfg=None, method: str = "auto",
                     allow_mirror: bool = False):
    """
    把樣品對齊到標準品，allow_mirror=True 時必要會自動翻面。

    鏡射的意義: 這是一片扁平的陶瓷件，翻面拍出來的外形是原本的鏡像。
    相似轉換 (旋轉+縮放+平移) 的行列式恆為正，數學上不可能把鏡像轉回來，
    硬對的結果是殘差爆掉、整圈邊界都變成假缺陷 (實測 p90 36.2px vs 4.4px)。

    **預設關閉的原因**: 一片刀的正反兩面各自建了標準品檔，而正反面的外形
    互為鏡像 —— 開著鏡射的話，「正面標準品」對上「反面樣品」會以完全相同的
    品質對上 (實測兩者都是 p90 4.39px)，形狀上根本分不出來。結果就是選錯面
    也不會有任何徵兆，但 ROI 會套到刀片錯誤的那一側，掃到的根本不是要看的
    那段刃口。關掉之後選錯面會直接得到 36px 的巨大誤差並判 UNRELIABLE，
    問題當場浮現。這也讓 pick_best_golden() 能靠形狀分辨正反面。

    只有在「同一面但可能翻拍」的情境才該打開。

    回傳 (實際使用的樣品結果, 轉換矩陣, 對位誤差p90, 是否鏡射, 對齊方法, 平均殘差)。
    """
    cfg = cfg or core.DEFAULT_CONFIG.alignment

    def _try(s):
        best, _ = core.compare_and_align(
            s.gray, golden.gray, s.mask, golden.mask,
            s.contour, golden.contour, cfg, method=method)
        M, res = core.refine_alignment_excluding_defects(
            s.contour, golden.contour, best.matrix, cfg)
        if res > best.residual:
            M, res = best.matrix, best.residual
        return s, M, core.robust_boundary_residual(golden, s, M), best.method, res

    cand = [_try(sample) + (False,)]
    if allow_mirror:
        m = _mirror_result(sample)
        if m is not None:
            cand.append(_try(m) + (True,))

    # 挑 p90 對位誤差最小的
    s, M, p90, method_name, res, mirrored = min(cand, key=lambda c: c[2])
    return s, M, p90, mirrored, method_name, res


def pick_best_golden(sample, names: List[str] = None, cfg=None, method: str = "auto"):
    """
    拿一個樣品去比對每一組標準品檔，挑出最像的那一組。

    回傳 (最佳名稱, ranking)。ranking 是 [(name, p90對位誤差, 錯誤訊息), ...]
    由好到差排序; 全部都失敗時最佳名稱是 None。

    **這件事做得到的關鍵是 align_to_golden 預設關掉鏡射。**
    不同料號靠輪廓形狀本來就分得出來; 但同一料號的正反面互為鏡像，
    開著鏡射的話兩面都會以相同品質對上 (實測都是 p90 4.39px)，
    完全無從分辨。關掉之後，對到錯的那一面會得到 36px 等級的殘差，
    正確的那一面才會是個位數 —— 差距大到可以直接當判別依據。

    樣品與各組標準品的工作解析度可能不同 (每組 register 時的 scale 未必
    一樣)，所以逐組把樣品縮到與該組相當的尺度再比，否則尺度差會讓
    對位誤差失去可比性。
    """
    names = names or list_goldens()
    ranking = []
    for name in names:
        try:
            profile = load_golden(name)
            golden = profile.result
            g_dim = max(golden.mask.shape[:2])
            s_dim = max(sample.mask.shape[:2])
            s_used = sample
            if s_dim > g_dim * 1.5:
                s_used = downscale_result(sample, g_dim / s_dim, f"auto-pick:{name}")
            _u, _M, p90, _mir, _meth, _res = align_to_golden(
                golden, s_used, cfg or core.DEFAULT_CONFIG.alignment,
                method=method, allow_mirror=False)
            ranking.append((name, float(p90), None))
        except Exception as e:
            ranking.append((name, float("inf"), str(e)))

    ranking.sort(key=lambda r: r[1])
    best = ranking[0][0] if ranking and np.isfinite(ranking[0][1]) else None
    return best, ranking


# =============================================================================
# 檢測
# =============================================================================

@dataclass
class InspectionResult:
    sample_path: str
    sample_stem: str
    golden_name: str
    verdict: str
    diff: object
    align_matrix: np.ndarray
    mirrored: bool
    align_method: str
    align_residual_px: float
    robust_residual_px: float
    sample_used: object
    golden: object
    profile: GoldenProfile
    defects: List[dict]
    # Edge appearance findings are evaluated after the geometry/mask comparison.
    # Keep them on the result so the final verdict and both report formats use
    # the same decision.
    edge_scan: object = None
    out_dir: str = ""
    files: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


def _describe_position(cx, cy, bbox):
    """把座標換成人看得懂的相對位置 (以物體邊界框為基準)。"""
    bx, by, bw, bh = bbox
    fx = (cx - bx) / bw if bw else 0.0
    fy = (cy - by) / bh if bh else 0.0
    horiz = "左" if fx < 0.34 else ("中" if fx < 0.67 else "右")
    vert = "上" if fy < 0.34 else ("中" if fy < 0.67 else "下")
    zone = ("正中" if (horiz == "中" and vert == "中") else f"{vert}{horiz}".replace("中中", ""))
    return float(fx), float(fy), zone


def _make_profile_from_result(name: str, source_image: str, result,
                               segmenter: str = "", scale: float = 1.0,
                               roi: Optional["core.RoiDefinition"] = None) -> GoldenProfile:
    """
    從已經算好的分割結果臨時組一個 GoldenProfile，不寫檔。

    給 GUI 用: GUI 已經把標準品分割好放在畫面上了 (使用者確認過的輪廓)，
    不需要、也不該重新走 register 那一套存檔流程，只是要借用同一套
    「對齊 -> 相減 -> 產報告」邏輯，所以在記憶體裡組一個等效的 profile。

    roi: 若這個標準品在 golden_profiles/ 底下已經用 set-roi 設過偵測範圍
    (例如只看某一段斜面)，GUI 端可以查出來一併帶進來，行為與 CLI 一致。
    """
    h, w = result.mask.shape[:2]
    x, y, bw, bh = cv2.boundingRect(result.contour_raw)
    return GoldenProfile(
        name=name, source_image=os.path.abspath(source_image),
        segmenter=segmenter, scale=float(scale),
        mask_area_px2=float(np.count_nonzero(result.mask)),
        n_contour_points=int(len(result.contour)),
        image_size=[int(w), int(h)], bbox=[int(x), int(y), int(bw), int(bh)],
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"), result=result, roi=roi,
    )


def _run_inspection(profile: GoldenProfile, sample, sample_path: str,
                     golden_name: str, method: str, cfg: core.Config,
                     allow_mirror: bool, scale: float, t0: float) -> InspectionResult:
    """共用核心: 對齊 -> 相減 -> 算出每個缺陷的位置與大小，組成 InspectionResult。"""
    golden = profile.result
    sample_used, M, p90, mirrored, align_method, align_res = align_to_golden(
        golden, sample, cfg.alignment, method=method, allow_mirror=allow_mirror)

    # 標準品有設定偵測範圍 (roi.json，例如「只看左側→三角頂→右尖端這一段刃口」)
    # 就套用限制: 只有這段範圍內的缺角/裂痕列入 verdict。
    # cfg 可能是共用的 DEFAULT_CONFIG，不能直接改它的 mask_diff，
    # 否則這個限制會滲漏到其他沒設 ROI 的標準品上。
    #
    # 被排除的差異不會消失 —— heatmap.png 一律把它們畫出來並標成 OUT-OF-ROI，
    # 所以「範圍設錯」跟「真的沒缺陷」在圖上分得出來。
    mask_diff_cfg = cfg.mask_diff
    if profile.roi is not None and not mask_diff_cfg.restrict_to_roi:
        mask_diff_cfg = _dc_replace(mask_diff_cfg, restrict_to_roi=True)

    diff = core.detect_defects_by_mask_diff(
        golden, sample_used, M, roi=profile.roi, cfg=mask_diff_cfg,
        alignment_residual_px=p90)

    # 缺陷位置: 標準品座標系 -> 樣品座標系 (使用者是在樣品照片上看缺陷)
    inv = core.invert_affine(M)
    Wm = sample_used.image.shape[1]

    def _to_original(x, y):
        """樣品工作座標 -> 原始照片全解析度座標 (有鏡射的話要翻回去)。"""
        xo = (Wm - 1 - x) if mirrored else x
        return [round(float(xo / scale), 1), round(float(y / scale), 1)]

    defects = []
    for i, b in enumerate(diff.missing_blobs, 1):
        cg = np.array([[b.centroid[0] - diff.pad, b.centroid[1] - diff.pad]])
        cs = core.transform_points(cg, inv)[0]
        fx, fy, zone = _describe_position(cg[0][0], cg[0][1], profile.bbox)
        pct = 100.0 * b.area_px2 / max(profile.mask_area_px2, 1.0)
        defects.append({
            "id": f"D{i}",
            "category": b.category,
            "category_zh": "缺角" if b.category == "chip" else "裂痕或孔洞",
            "area_px2": round(float(b.area_px2), 1),
            "area_percent_of_part": round(float(pct), 3),
            "max_width_px": round(float(b.max_thickness_px), 2),
            "length_px": round(float(b.length_px), 1),
            "centroid_golden_frame": [round(float(cg[0][0]), 1), round(float(cg[0][1]), 1)],
            "centroid_sample_frame": [round(float(cs[0]), 1), round(float(cs[1]), 1)],
            "centroid_original_image": _to_original(cs[0], cs[1]),
            "bbox_golden_frame": [int(v) for v in
                                  (b.bbox[0] - diff.pad, b.bbox[1] - diff.pad,
                                   b.bbox[2], b.bbox[3])],
            "relative_x": round(fx, 3),
            "relative_y": round(fy, 3),
            "zone": zone,
        })

    verdict = "UNRELIABLE" if not diff.trusted else ("NG" if defects else "OK")

    return InspectionResult(
        sample_path=os.path.abspath(sample_path),
        sample_stem=os.path.splitext(os.path.basename(sample_path))[0],
        golden_name=golden_name, verdict=verdict, diff=diff, align_matrix=M,
        mirrored=mirrored, align_method=align_method,
        align_residual_px=float(align_res), robust_residual_px=float(p90),
        sample_used=sample_used, golden=golden, profile=profile, defects=defects,
        elapsed_s=time.time() - t0,
    )


def inspect_sample(sample_path: str, golden_name: str = "default",
                    segmenter: str = None, scale: float = None,
                    click=None, method: str = "auto", cfg: core.Config = None,
                    allow_mirror: bool = False, use_cache: bool = True) -> InspectionResult:
    """載入標準品檔 -> 分割樣品 -> 對齊 -> 相減 -> 算出每個缺陷的位置與大小。"""
    t0 = time.time()
    cfg = cfg or core.DEFAULT_CONFIG
    profile = load_golden(golden_name)

    segmenter = segmenter or profile.segmenter
    scale = profile.scale if scale is None else scale

    sample = segment_one(sample_path, segmenter, scale, click, use_cache)
    return _run_inspection(profile, sample, sample_path, golden_name,
                           method, cfg, allow_mirror, scale, t0)


def inspect_from_results(golden_result, golden_path: str, sample_result, sample_path: str,
                          golden_name: str = "session", segmenter: str = "",
                          scale: float = 1.0, method: str = "auto",
                          cfg: core.Config = None, allow_mirror: bool = False,
                          roi: Optional["core.RoiDefinition"] = None) -> InspectionResult:
    """
    用已經算好的分割結果做檢測，不必先 register、也不會重新分割。

    給 GUI 用: 使用者已經在畫面上點擊確認過標準品/樣品的分割結果，
    這裡直接借用那兩個結果算對齊+相減+報告，確保「畫面上看到的輪廓」
    與「拿去比對、存檔的輪廓」永遠是同一個 (不會因為重算 SAM2 而跑掉)。

    roi: 若這個標準品在 golden_profiles/<golden_name>/roi.json 已經設過偵測
    範圍，呼叫端可用 load_roi_for_golden(golden_name) 查出來傳進來。
    """
    t0 = time.time()
    cfg = cfg or core.DEFAULT_CONFIG
    profile = _make_profile_from_result(golden_name, golden_path, golden_result,
                                        segmenter, scale, roi=roi)
    return _run_inspection(profile, sample_result, sample_path, golden_name,
                           method, cfg, allow_mirror, scale, t0)


# =============================================================================
# 視覺化
# =============================================================================

def render_overlay(r: InspectionResult) -> np.ndarray:
    """把缺陷直接畫在樣品照片上 (若有鏡射，畫在鏡射後的照片，方向與標準品一致)。"""
    vis = r.sample_used.image.copy()
    H, W = vis.shape[:2]
    s = float(np.clip(W / 1600.0, 0.45, 3.0))
    t_thin, t_bold = max(1, int(2 * s)), max(2, int(3 * s))
    inv = core.invert_affine(r.align_matrix)
    diff = r.diff

    # 標準品輪廓 (原本應該長這樣) + 樣品實際輪廓
    g_in_s = core.transform_points(
        np.asarray(r.golden.contour, dtype=np.float64), inv).astype(np.int32)
    cv2.polylines(vis, [g_in_s.reshape(-1, 1, 2)], True, (0, 220, 0), t_thin, cv2.LINE_AA)
    cv2.polylines(vis, [r.sample_used.contour_raw], True, (60, 60, 255), t_thin, cv2.LINE_AA)

    # 缺料/多料塗色
    T = np.array([[1.0, 0.0, diff.pad], [0.0, 1.0, diff.pad]])
    back = core.invert_affine(core.compose_affine(T, r.align_matrix))
    miss = cv2.warpAffine(diff.missing_mask, core.to_2x3(back), (W, H),
                           flags=cv2.INTER_NEAREST) > 0
    extra = cv2.warpAffine(diff.extra_mask, core.to_2x3(back), (W, H),
                            flags=cv2.INTER_NEAREST) > 0
    ov = vis.copy()
    ov[miss] = (0, 0, 255)
    ov[extra] = (255, 140, 0)
    cv2.addWeighted(ov, 0.45, vis, 0.55, 0, vis)

    for d, b in zip(r.defects, diff.missing_blobs):
        if len(b.contour) < 3:
            continue
        cs = core.transform_points(b.contour, inv).astype(np.int32)
        cv2.polylines(vis, [cs.reshape(-1, 1, 2)], True, (0, 255, 255), t_bold, cv2.LINE_AA)
        cx, cy = cs.mean(axis=0).astype(int)
        tag = "CRACK" if b.category == "crack_or_hole" else "CHIP"
        core._draw_label(vis, f"{d['id']} {tag} {b.area_px2:.0f}px2 w{b.max_thickness_px:.0f}",
                         (int(cx), int(cy)), 0.7 * s, (0, 255, 255), max(2, int(2 * s)))

    untrusted = r.verdict == "UNRELIABLE"
    vcol = (0, 165, 255) if untrusted else ((0, 0, 255) if r.verdict == "NG" else (0, 200, 0))
    y = int(50 * s)
    core._draw_label(vis, f"{r.verdict}   loss = {diff.area_loss_percent:.2f}%",
                     (int(16 * s), y), 1.3 * s, vcol, max(3, int(3 * s)))
    lines = []
    if untrusted:
        lines.append(f"!! NOT ALIGNED ({diff.residual_px:.1f} > {diff.trust_limit_px:.1f} px) "
                     f"- NUMBERS NOT RELIABLE !!")
    lines += [
        f"golden      : {r.golden_name}",
        f"defects     : {len(r.defects)}  missing {diff.missing_area_px2:.0f} px^2",
        f"max width   : {diff.max_thickness_px:.1f} px",
        f"align       : {r.align_method}{' +mirror' if r.mirrored else ''}  "
        f"p90 {r.robust_residual_px:.1f} px  tol {diff.tolerance_px:.1f} px",
    ]
    if r.edge_scan is not None:
        lines.append(f"edge scan   : {r.edge_scan.n_anomalies} appearance anomaly(s)")
    for i, line in enumerate(lines):
        y += int(40 * s)
        col = (0, 165, 255) if (untrusted and i == 0) else (255, 255, 255)
        core._draw_label(vis, line, (int(16 * s), y), 0.75 * s, col, max(2, int(2 * s)))
    return vis


def render_defect_crop(r: InspectionResult, idx: int, overlay: np.ndarray) -> Optional[np.ndarray]:
    """單一缺陷的放大特寫。"""
    b = r.diff.missing_blobs[idx]
    if len(b.contour) < 3:
        return None
    inv = core.invert_affine(r.align_matrix)
    cs = core.transform_points(b.contour, inv).astype(np.int32)
    H, W = overlay.shape[:2]
    x0, y0 = cs[:, 0].min(), cs[:, 1].min()
    x1, y1 = cs[:, 0].max(), cs[:, 1].max()
    pad = int(max(60, 0.8 * max(x1 - x0, y1 - y0)))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    return overlay[y0:y1, x0:x1].copy()


# =============================================================================
# 報告
# =============================================================================

def build_report_text(r: InspectionResult) -> str:
    d = r.diff
    p = r.profile
    W = 80
    L = []
    A = L.append

    A("=" * W)
    A("陶瓷片缺陷檢測報告")
    A("=" * W)
    A(f"檢測時間      : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    A(f"樣品影像      : {r.sample_path}")
    A(f"標準品檔      : {r.golden_name}  (來源 {p.source_image})")
    A(f"分割方式      : {p.segmenter}    工作解析度: {p.scale}x -> "
      f"{p.image_size[0]}x{p.image_size[1]}")
    if p.roi is not None:
        A(f"偵測範圍      : 限制在輪廓 index {p.roi.start_idx}-{p.roi.end_idx}/{p.roi.n_points} "
          f"(其餘範圍的差異一律不列入判定)")
    A(f"耗時          : {r.elapsed_s:.2f} 秒")
    A("")

    A("-" * W)
    if r.verdict == "UNRELIABLE":
        A(f"判定: UNRELIABLE  —— 兩個形狀沒有對上，以下數值不可信")
    else:
        A(f"判定: {r.verdict}    缺料 {d.area_loss_percent:.2f}%    "
          f"{len(r.defects)} 個缺陷區塊")
    A("-" * W)
    A("")

    A("[分割品質]  兩張的遮罩面積差太多通常代表分割抓錯東西")
    sa = float(np.count_nonzero(r.sample_used.mask))
    A(f"  標準品遮罩 : {p.mask_area_px2:10.0f} px^2   輪廓點數 {p.n_contour_points}")
    A(f"  樣品遮罩   : {sa:10.0f} px^2   輪廓點數 {len(r.sample_used.contour)}")
    A(f"  面積比     : {sa / max(p.mask_area_px2, 1):.4f}  (樣品/標準品)")
    A("")

    A("[對齊品質]  這一段決定下面的缺陷數字可不可信")
    A(f"  對齊方法   : {r.align_method}{' + 鏡射' if r.mirrored else ''}")
    A(f"  樣品鏡射   : {'是 (翻面拍攝，已自動翻回來)' if r.mirrored else '否'}")
    A(f"  輪廓平均殘差: {r.align_residual_px:.2f} px   "
      f"(會被缺陷本身拉高，僅供參考)")
    A(f"  對位誤差p90 : {r.robust_residual_px:.2f} px   "
      f"可信上限 {d.trust_limit_px:.2f} px  ->  "
      f"{'可信' if d.trusted else '不可信'}")
    A(f"  相減容差   : {d.tolerance_px:.2f} px  "
      f"(小於此距離的邊界差異視為對位誤差，不算缺陷)")
    A("")

    A(f"[缺陷清單]  共 {len(r.defects)} 個  "
      f"(座標為工作解析度下的標準品/樣品座標)")
    if not r.defects:
        A("  (沒有偵測到缺陷)")
    for d_ in r.defects:
        A(f"  {d_['id']}  {d_['category'].upper():13s} {d_['category_zh']}")
        A(f"      面積     : {d_['area_px2']:9.1f} px^2  "
          f"({d_['area_percent_of_part']:.3f}% of 標準品)")
        A(f"      最粗/最長: {d_['max_width_px']:6.2f} px / {d_['length_px']:.1f} px")
        A(f"      中心座標 : 標準品系 {tuple(d_['centroid_golden_frame'])}   "
          f"樣品系 {tuple(d_['centroid_sample_frame'])}")
        A(f"      原圖座標 : {tuple(d_['centroid_original_image'])}  "
          f"<- 在原始照片上找這個位置")
        A(f"      邊界框   : x={d_['bbox_golden_frame'][0]} y={d_['bbox_golden_frame'][1]} "
          f"w={d_['bbox_golden_frame'][2]} h={d_['bbox_golden_frame'][3]}")
        A(f"      相對位置 : 水平 {d_['relative_x'] * 100:.0f}% / "
          f"垂直 {d_['relative_y'] * 100:.0f}%  ->  {d_['zone']}")
    A("")

    if r.edge_scan is not None:
        A(f"[Edge appearance scan]  {r.edge_scan.n_anomalies} anomaly region(s)")
        if r.edge_scan.anomalies:
            for i, anomaly in enumerate(r.edge_scan.anomalies, 1):
                A(f"  E{i}: area={anomaly.area_px2:.0f}px^2  "
                  f"peak={anomaly.peak_darkness:.1f}L ({anomaly.peak_k:.1f}x)  "
                  f"arc={anomaly.arc_from}-{anomaly.arc_to}")
        A("")

    if d.borderline_blobs:
        A(f"[疑似對位誤差]  {len(d.borderline_blobs)} 塊 "
          f"共 {d.borderline_area_px2:.0f} px^2 —— 已排除，不算缺陷")
        A(f"  最粗處都不到容差的 {core.DEFAULT_CONFIG.mask_diff.min_thickness_k:.1f} 倍 "
          f"({d.tolerance_px * core.DEFAULT_CONFIG.mask_diff.min_thickness_k:.1f} px)，")
        A(f"  這種薄片和「邊界錯開一點」在幾何上無從區分，沒有證據說它是缺陷。")
        for b in d.borderline_blobs:
            A(f"    - 面積 {b.area_px2:7.0f} px^2  最粗 {b.max_thickness_px:5.2f} px  "
              f"最長 {b.length_px:.0f} px")
        A("")

    if d.no_evidence_blobs:
        A(f"[沒有影像證據]  {len(d.no_evidence_blobs)} 塊 "
          f"共 {d.no_evidence_area_px2:.0f} px^2 —— 已排除，不算缺陷")
        A(f"  這幾塊是「四周都被樣品材料包起來」的孔洞，但照片上該處並不比周圍暗。")
        A(f"  真的裂痕/孔洞會有陰影，分割雜訊造成的假洞則落在亮度均勻的表面上。")
        for b in d.no_evidence_blobs:
            A(f"    - 面積 {b.area_px2:7.0f} px^2  最粗 {b.max_thickness_px:5.2f} px  "
              f"最長 {b.length_px:.0f} px  "
              f"暗度差 {b.evidence_contrast:+.1f}L (需要 {b.evidence_needed:.1f}L)")
        A("")

    if d.out_of_scope_blobs:
        A(f"[偵測範圍外]  {len(d.out_of_scope_blobs)} 塊 "
          f"共 {d.out_of_scope_area_px2:.0f} px^2 —— 已排除，不算缺陷")
        A(f"  這片標準品設定只偵測指定的輪廓範圍 (例如某一段斜面)，範圍外的差異")
        A(f"  一律不列入判定，即使實際存在也不影響 verdict。")
        for b in d.out_of_scope_blobs:
            A(f"    - 面積 {b.area_px2:7.0f} px^2  最粗 {b.max_thickness_px:5.2f} px  "
              f"最長 {b.length_px:.0f} px  ({b.category})")
        A("")

    A("[多料區]  樣品比標準品多出來的部分，不計入損耗")
    A(f"  總面積     : {d.extra_area_px2:.0f} px^2  "
      f"({100.0 * d.extra_area_px2 / max(p.mask_area_px2, 1):.2f}% of 標準品)")
    A(f"  說明       : 這個數字大通常代表對位還有誤差或分割邊緣不穩，"
      f"不一定是真的多料")
    A("")

    A("[判讀提示]")
    if not d.trusted:
        A("  * 對位誤差超標，整圈邊界的錯位都會被當成缺陷。先確認兩張是同一種件、")
        A("    拍攝距離角度接近，再看缺陷數字。")
    elif r.edge_scan is not None and r.edge_scan.anomalies:
        A(f"  * Edge appearance scan found {r.edge_scan.n_anomalies} anomaly region(s); "
          "the sample is NG even though the contour-mask comparison found no missing material.")
        A("    Review the edge-scan and edge-defects images for the marked location.")
    elif not r.defects:
        A("  * 沒有偵測到缺陷。若肉眼看得到瑕疵卻沒抓到，可調小 ")
        A("    mask_diff.min_blob_area_px2 (目前的面積下限) 或檢查分割有沒有把裂痕填掉。")
    else:
        big = max(r.defects, key=lambda x: x["area_px2"])
        A(f"  * 最大的缺陷是 {big['id']} ({big['category_zh']})，"
          f"位於物體{big['zone']}，面積 {big['area_px2']:.0f} px^2。")
        thin = [x for x in r.defects if x["max_width_px"] < 3 * d.tolerance_px]
        if thin:
            A(f"  * 有 {len(thin)} 個區塊的寬度接近相減容差 ({d.tolerance_px:.1f} px)，")
            A(f"    這種可能是對位誤差造成的假缺陷，建議看 overlay 圖確認: "
              f"{', '.join(x['id'] for x in thin)}")
    A("")

    A("[輸出檔案]")
    for k, v in r.files.items():
        A(f"  {k:12s}: {v}")
    A("=" * W)
    return "\n".join(L)


def build_report_dict(r: InspectionResult) -> dict:
    d = r.diff
    p = r.profile
    return {
        "sample_image": r.sample_path,
        "sample_stem": r.sample_stem,
        "inspected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(r.elapsed_s, 3),
        "verdict": r.verdict,
        "golden_profile": p.to_dict(),
        "segmentation": {
            "golden_mask_area_px2": p.mask_area_px2,
            "sample_mask_area_px2": float(np.count_nonzero(r.sample_used.mask)),
            "sample_contour_points": int(len(r.sample_used.contour)),
            "area_ratio": round(float(np.count_nonzero(r.sample_used.mask)) /
                                max(p.mask_area_px2, 1), 4),
        },
        "alignment": {
            "method": r.align_method,
            "mirrored": r.mirrored,
            "matrix": np.asarray(r.align_matrix, dtype=float).tolist(),
            "contour_residual_px": round(r.align_residual_px, 3),
            "robust_residual_p90_px": round(r.robust_residual_px, 3),
            "trust_limit_px": round(d.trust_limit_px, 3),
            "trusted": bool(d.trusted),
        },
        "mask_diff": {
            "tolerance_px": round(d.tolerance_px, 3),
            "missing_area_px2": d.missing_area_px2,
            "extra_area_px2": d.extra_area_px2,
            "area_loss_percent": round(d.area_loss_percent, 4),
            "max_width_px": round(d.max_thickness_px, 3),
            "n_defects": len(r.defects),
            "n_chips": sum(1 for x in r.defects if x["category"] == "chip"),
            "n_cracks": sum(1 for x in r.defects if x["category"] == "crack_or_hole"),
        },
        "borderline": {
            "count": len(d.borderline_blobs),
            "area_px2": d.borderline_area_px2,
            "items": [{"area_px2": b.area_px2, "max_width_px": round(b.max_thickness_px, 2),
                       "length_px": b.length_px} for b in d.borderline_blobs],
        },
        "no_evidence": {
            "count": len(d.no_evidence_blobs),
            "area_px2": d.no_evidence_area_px2,
            "items": [{"area_px2": b.area_px2, "max_width_px": round(b.max_thickness_px, 2),
                       "length_px": b.length_px,
                       "contrast_L": round(b.evidence_contrast, 2),
                       "contrast_needed_L": round(b.evidence_needed, 2)}
                      for b in d.no_evidence_blobs],
        },
        "out_of_scope": {
            "count": len(d.out_of_scope_blobs),
            "area_px2": d.out_of_scope_area_px2,
            "items": [{"area_px2": b.area_px2, "max_width_px": round(b.max_thickness_px, 2),
                       "length_px": b.length_px, "category": b.category}
                      for b in d.out_of_scope_blobs],
        },
        "edge_scan": {
            "performed": r.edge_scan is not None,
            "n_anomalies": r.edge_scan.n_anomalies if r.edge_scan is not None else 0,
            "threshold_L": round(r.edge_scan.threshold_L, 3) if r.edge_scan is not None else None,
            "noise_L": round(r.edge_scan.noise_L, 3) if r.edge_scan is not None else None,
            "anomalies": [
                {
                    "id": f"E{i}", "area_px2": round(a.area_px2, 3),
                    "peak_darkness_L": round(a.peak_darkness, 3),
                    "peak_k": round(a.peak_k, 3),
                    "arc_from": a.arc_from, "arc_to": a.arc_to,
                    "depth_from_px": round(a.depth_from_px, 3),
                    "depth_to_px": round(a.depth_to_px, 3),
                }
                for i, a in enumerate(r.edge_scan.anomalies, 1)
            ] if r.edge_scan is not None else [],
        },
        "defects": r.defects,
        "files": r.files,
    }


def run_edge_scan(r: InspectionResult, cfg: "edge_scan.EdgeScanConfig" = None):
    """
    沿 ROI 掃描刃口外觀，抓「輪廓沒變、但表面有裂痕/崩損」的缺陷。

    直接沿用 r 裡已經算好的對齊結果，不重跑分割。需要標準品有設 ROI ——
    沒有 ROI 就不知道要掃哪一段刃口。

    重要: 這是輔助判讀用的圖，自動門檻目前不可靠 (會誤報尖端、漏掉真缺陷)，
    詳見 edge_scan 模組開頭的「現況與限制」。不要拿它的 n_anomalies 當判定。
    """
    roi = r.profile.roi
    if roi is None or not getattr(roi, "n_points", None):
        return None, None

    golden = r.golden
    h, w = golden.image.shape[:2]
    img_aligned = cv2.warpAffine(r.sample_used.image, r.align_matrix, (w, h),
                                  flags=cv2.INTER_LINEAR)
    mask_aligned = cv2.warpAffine(r.sample_used.mask, r.align_matrix, (w, h),
                                   flags=cv2.INTER_NEAREST)
    resampled, _ = core.canonical_resample(golden.contour, roi.n_points)
    arc = resampled[core.roi_index_slice(roi.n_points, roi.start_idx, roi.end_idx)]

    res = edge_scan.scan_edge(img_aligned, mask_aligned, arc,
                               golden_image=golden.image, golden_mask=golden.mask, cfg=cfg)
    return res, img_aligned


def _golden_to_original(pts: np.ndarray, r: InspectionResult, orig_shape) -> np.ndarray:
    """
    標準品座標 -> 樣品原始照片座標。

    三段換算: 反轉對齊矩陣回到樣品工作座標 -> 有鏡射就翻回去 ->
    除以工作解析度倍率放回全解析度。倍率不從參數拿而是用影像寬度反推，
    因為 CLI 與 GUI 兩條路徑用的縮放倍率不同 (見 gui._run_worker)。
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    work = core.transform_points(pts, core.invert_affine(r.align_matrix))
    wm = r.sample_used.image.shape[1]
    if r.mirrored:
        work[:, 0] = wm - 1 - work[:, 0]
    scale = wm / float(orig_shape[1])
    return work / max(scale, 1e-9)


def render_edge_defects_on_photo(r: InspectionResult, scan, max_dim: int = 900,
                                  inset_px: int = 430, half_win: int = 240):
    """
    把刃口異常框在「樣品的原始照片」上，右邊附全解析度特寫。

    為什麼一定要有特寫: 裂紋的對比極低 (實測峰值只比正常刃口暗 38 L)，
    在縮到 900px 的全景圖上肉眼根本看不到，只框一個紅框等於沒框。
    特寫直接從全解析度原圖裁，不經過任何縮放，才看得到裂紋本身。
    """
    from sam2_segment import load_image_bgr

    orig = load_image_bgr(r.sample_path)
    oh, ow = orig.shape[:2]

    main = orig.copy()
    arc_o = _golden_to_original(scan.arc_xy, r, orig.shape)
    cv2.polylines(main, [arc_o.round().astype(np.int32)], False, (255, 0, 255), 3,
                   cv2.LINE_AA)

    insets = []
    for i, a in enumerate(scan.anomalies, 1):
        cx, cy = _golden_to_original([a.centroid_xy], r, orig.shape)[0]
        # 全景圖上的框: 畫得夠大才看得到位置 (框裡的東西本來就看不清)
        rad = max(int(half_win * 0.55), 40)
        cv2.rectangle(main, (int(cx - rad), int(cy - rad)), (int(cx + rad), int(cy + rad)),
                       (0, 0, 255), 4)
        core._draw_label(main, f"E{i}", (int(cx + rad) + 10, int(cy)), 1.6, (0, 0, 255), 4)

        x0 = int(np.clip(cx - half_win, 0, max(ow - 2 * half_win, 0)))
        y0 = int(np.clip(cy - half_win, 0, max(oh - 2 * half_win, 0)))
        crop = orig[y0:y0 + 2 * half_win, x0:x0 + 2 * half_win].copy()
        if crop.size == 0:
            continue
        if len(a.contour) >= 3:
            c = _golden_to_original(a.contour, r, orig.shape) - [x0, y0]
            cv2.polylines(crop, [c.round().astype(np.int32)], True, (0, 0, 255), 2,
                           cv2.LINE_AA)
            # 貼著裂紋的紅框太細看不出來，外面再套一個留邊的方框指引視線
            bx, by, bw, bh = cv2.boundingRect(c.round().astype(np.int32))
            pad_ = 18
            cv2.rectangle(crop, (bx - pad_, by - pad_), (bx + bw + pad_, by + bh + pad_),
                           (0, 220, 255), 2)
        crop = cv2.resize(crop, (inset_px, inset_px), interpolation=cv2.INTER_CUBIC)
        core._draw_label(crop, f"E{i}  {a.peak_darkness:.0f}L ({a.peak_k:.1f}x)",
                          (8, 24), 0.55, (0, 0, 255), 2)
        insets.append(crop)

    s = min(1.0, max_dim / float(max(oh, ow)))
    main = cv2.resize(main, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if not insets:
        return main

    col = cv2.vconcat(insets) if len(insets) > 1 else insets[0]
    ph = main.shape[0]
    if col.shape[0] < ph:
        # 特寫比全景短就上下均分留白，看起來才像刻意排版而不是缺一塊
        gap = ph - col.shape[0]
        top = np.full((gap // 2, col.shape[1], 3), 25, np.uint8)
        bot = np.full((gap - gap // 2, col.shape[1], 3), 25, np.uint8)
        col = cv2.vconcat([top, col, bot])
    elif col.shape[0] > ph:
        main = cv2.vconcat([main, np.full((col.shape[0] - ph, main.shape[1], 3), 25,
                                           np.uint8)])
    return cv2.hconcat([main, np.full((main.shape[0], 6, 3), 255, np.uint8), col])


def save_results(r: InspectionResult, out_root: str = RESULT_ROOT) -> InspectionResult:
    """以樣品影像檔名為資料夾與檔名，把所有資訊存下來。"""
    stem = r.sample_stem
    out_dir = os.path.join(out_root, stem)
    os.makedirs(out_dir, exist_ok=True)
    r.out_dir = out_dir

    # 先清掉這個樣品之前留下的檔案 —— 否則同一張樣品前後兩次檢測若缺陷數不同
    # (例如調過門檻重跑)，上一次多出來的 _D3.png/_D4.png 會殘留，
    # 讓人以為這次檢測也有那些缺陷。只清這個資料夾自己的檔，不動別的樣品。
    prefix = f"{stem}_"
    for name in os.listdir(out_dir):
        if name.startswith(prefix):
            try:
                os.remove(os.path.join(out_dir, name))
            except OSError:
                pass

    def path(suffix):
        return os.path.join(out_dir, f"{stem}_{suffix}")

    # Surface/appearance defects may not alter the contour.  Evaluate the
    # edge scan before drawing or serializing the report so it can affect the
    # verdict consistently.
    scan = None
    img_aligned = None
    try:
        scan, img_aligned = run_edge_scan(r)
        r.edge_scan = scan
        if scan is not None and scan.anomalies and r.diff.trusted:
            r.verdict = "NG"
    except Exception as e:
        print(f"[EdgeScan] appearance scan failed: {e}")

    overlay = render_overlay(r)
    files = {}
    files["overlay"] = path("overlay.png")
    core.imwrite_unicode(files["overlay"], overlay)

    files["diff"] = path("diff.png")
    core.save_diff_debug_image(r.diff, files["diff"])

    # 偏差熱圖: 不套用任何門檻，連被判為 borderline / 範圍外的差異都畫出來。
    # 判定 OK 但肉眼看得到瑕疵時，先看這張圖確認到底是「沒偵測到」
    # 還是「偵測到了但被門檻擋掉」。
    files["heatmap"] = path("heatmap.png")
    core.save_deviation_heatmap(r.diff, files["heatmap"])

    # 刃口外觀掃描: 遮罩相減看不到「輪廓沒變的裂痕/崩損」，這張展開圖補那個洞。
    # 失敗不該讓整份報告作廢 —— 少一張輔助圖而已，印出來讓人知道就好。
    try:
        if scan is not None:
            files["edge_scan"] = path("edgescan.png")
            core.imwrite_unicode(files["edge_scan"], edge_scan.render_edge_scan(scan))
            files["edge_scan_on_image"] = path("edgescan_on_image.png")
            core.imwrite_unicode(files["edge_scan_on_image"],
                                  edge_scan.draw_on_image(img_aligned, scan))
            # 框在原始照片上 + 全解析度特寫 (裂紋在縮圖上看不見，一定要特寫)
            if scan.anomalies:
                files["edge_defects"] = path("edge_defects.png")
                core.imwrite_unicode(files["edge_defects"],
                                      render_edge_defects_on_photo(r, scan))
    except Exception as e:
        print(f"[EdgeScan] 刃口掃描失敗 (不影響其他結果): {e}")

    files["golden_mask"] = path("mask_golden.png")
    core.imwrite_unicode(files["golden_mask"], r.diff.golden_mask)
    files["sample_mask"] = path("mask_sample_aligned.png")
    core.imwrite_unicode(files["sample_mask"], r.diff.sample_mask_aligned)
    files["missing_mask"] = path("mask_missing.png")
    core.imwrite_unicode(files["missing_mask"], r.diff.missing_mask)

    for i, d_ in enumerate(r.defects):
        crop = render_defect_crop(r, i, overlay)
        if crop is not None:
            k = f"defect_{d_['id']}"
            files[k] = path(f"{d_['id']}.png")
            core.imwrite_unicode(files[k], crop)

    files["report_txt"] = path("report.txt")
    files["report_json"] = path("report.json")
    r.files = files

    with open(files["report_json"], "w", encoding="utf-8") as f:
        json.dump(build_report_dict(r), f, ensure_ascii=False, indent=2)
    with open(files["report_txt"], "w", encoding="utf-8") as f:
        f.write(build_report_text(r))
    return r


# =============================================================================
# CLI
# =============================================================================

def _parse_point(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 2:
        raise argparse.ArgumentTypeError("需要 x,y 兩個數值")
    return tuple(v)


def _parse_rect(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("需要 x,y,w,h 四個數值")
    return v


def main():
    ap = argparse.ArgumentParser(
        description="標準品建檔 + 瑕疵品檢測 (兩張遮罩相減)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="範例:\n"
               "  python inspection.py register test_data/S__119955465_0.jpg --name default\n"
               "  python inspection.py inspect  test_data/S__119955466_0.jpg\n"
               "  python inspection.py list\n")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("register", help="把一張乾淨的標準品照片建檔")
    r.add_argument("image", help="標準品照片")
    r.add_argument("--name", default="default", help="標準品檔名 (預設 default)")
    r.add_argument("--segmenter", default=DEFAULT_SEGMENTER,
                    choices=["sam2", "sam2_ultralytics", "color", "threshold"],
                    help="預設 sam2 (不受陰影影響，且會自動決定提示點免點擊)")
    r.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="工作解析度縮放")
    r.add_argument("--click", type=_parse_point, default=None, help="SAM2 用的點擊座標 x,y")
    r.add_argument("--roi-rect", type=_parse_rect, default=None, help="可選的 ROI x,y,w,h")
    r.add_argument("--note", default="", help="備註")

    i = sub.add_parser("inspect", help="檢測一張瑕疵品照片")
    i.add_argument("image", help="待測樣品照片")
    i.add_argument("--golden", default="default", help="要比對的標準品檔名")
    i.add_argument("--segmenter", default=None, help="預設沿用標準品建檔時的設定")
    i.add_argument("--scale", type=float, default=None)
    i.add_argument("--click", type=_parse_point, default=None)
    i.add_argument("--method", default="auto", choices=["auto", "orb", "icp"])
    i.add_argument("--allow-mirror", action="store_true",
                    help="允許鏡射比對。預設關閉 —— 正反面的外形互為鏡像，"
                         "開著會讓「選錯面」也能完美對上而看不出問題 (見 align_to_golden)")
    i.add_argument("--auto-golden", action="store_true",
                    help="自動從所有已建檔的標準品中挑出最像的那一組")
    i.add_argument("--no-cache", action="store_true")
    i.add_argument("--min-area", type=float, default=None,
                    help="缺陷面積下限 px^2 (調小可抓更細的裂痕)")
    i.add_argument("--out", default=RESULT_ROOT, help="結果輸出根目錄")

    sub.add_parser("list", help="列出已建檔的標準品")

    lc = sub.add_parser("label-contour", help="畫出標準品輪廓的編號分段圖，方便指出要限制的範圍")
    lc.add_argument("--name", default="default")
    lc.add_argument("--label-n", type=int, default=400, help="分段數 (數字越大越精細)")
    lc.add_argument("--out", default=None, help="輸出路徑，預設 golden_profiles/<name>/contour_labeled.png")

    sr = sub.add_parser("set-roi", help="把偵測範圍限制在輪廓的某一段 (例如指定的斜面)")
    sr.add_argument("--name", default="default")
    sr.add_argument("start", type=int, help="起始索引 (對應 label-contour 圖上的編號)")
    sr.add_argument("end", type=int, help="結束索引 (沿 CCW 方向從 start 走到 end)")
    sr.add_argument("--label-n", type=int, default=400, help="要跟畫圖時用的 --label-n 一致")

    cr = sub.add_parser("clear-roi", help="取消某個標準品的偵測範圍限制 (改回看整條輪廓)")
    cr.add_argument("--name", default="default")

    args = ap.parse_args()

    if args.cmd == "list":
        names = list_goldens()
        if not names:
            print("目前沒有任何標準品檔。用 register 先建檔。")
            return
        print(f"已建檔的標準品 ({PROFILE_DIR}):")
        for n in names:
            p = load_golden(n)
            roi_tag = (f"  ROI=[{p.roi.start_idx}-{p.roi.end_idx}/{p.roi.n_points}]"
                      if p.roi is not None else "")
            print(f"  {n:16s} 面積={p.mask_area_px2:9.0f}px^2  "
                  f"輪廓點={p.n_contour_points:5d}  {p.segmenter}@{p.scale}  "
                  f"{p.created_at}  {os.path.basename(p.source_image)}{roi_tag}")
        return

    if args.cmd == "label-contour":
        profile = load_golden(args.name)
        result = profile.result
        resampled, centroid = core.canonical_resample(result.contour, args.label_n)
        vis = result.image.copy()
        W = vis.shape[1]
        s = float(np.clip(W / 1600.0, 0.6, 3.0))
        cv2.polylines(vis, [resampled.astype(np.int32).reshape(-1, 1, 2)], True,
                      (0, 200, 0), max(1, int(1.5 * s)), cv2.LINE_AA)
        tick = max(1, args.label_n // 40)
        label_step = tick * 2
        for i in range(0, args.label_n, tick):
            p = resampled[i]
            normal = p - centroid
            normal = normal / (np.linalg.norm(normal) + 1e-9)
            is_label = (i % label_step == 0)
            color = (0, 140, 255) if is_label else (0, 200, 0)
            r = max(3, int(4 * s)) if is_label else max(1, int(2 * s))
            cv2.circle(vis, tuple(p.astype(int)), r, color, -1, cv2.LINE_AA)
            if is_label:
                pos = (p + normal * 20 * s).astype(int)
                core._draw_label(vis, str(i), tuple(pos), 0.5 * s, (0, 140, 255), max(1, int(2 * s)))
        out = args.out or os.path.join(PROFILE_DIR, args.name, "contour_labeled.png")
        core.imwrite_unicode(out, vis)
        print(f"[LabelContour] '{args.name}' 共 {args.label_n} 個索引點 (0~{args.label_n-1})，已存至 {out}")
        print(f"  接著用: python inspection.py set-roi START END --name {args.name} "
              f"--label-n {args.label_n}")
        return

    if args.cmd == "set-roi":
        profile = load_golden(args.name)
        roi = build_roi_from_labeled_range(profile, args.start, args.end, args.label_n)
        path = save_roi_for_golden(args.name, roi)
        preview = render_roi_preview(profile, roi)
        preview_path = os.path.join(PROFILE_DIR, args.name, "roi_preview.png")
        core.imwrite_unicode(preview_path, preview)
        print(f"[SetRoi] 標準品 '{args.name}' 的偵測範圍已設定並存至 {path}")
        print(f"  對應到比對用的座標系: index {roi.start_idx}-{roi.end_idx} / {roi.n_points}")
        print(f"  確認圖: {preview_path}  <- 紅線是實際會拿去偵測的範圍，先看這張確認選對了")
        print(f"  之後這個標準品的所有檢測都只會在紅線範圍內判定缺陷，其餘一律排除。")
        return

    if args.cmd == "clear-roi":
        if clear_roi_for_golden(args.name):
            print(f"[ClearRoi] 已取消 '{args.name}' 的偵測範圍限制，改回看整條輪廓。")
        else:
            print(f"[ClearRoi] '{args.name}' 本來就沒有設定偵測範圍。")
        return

    if args.cmd == "register":
        p = register_golden(args.image, args.name, args.segmenter, args.scale,
                            args.click, args.roi_rect, args.note)
        d, *_ = _profile_paths(args.name)
        print(f"[Register] 標準品 '{args.name}' 已建檔 -> {d}")
        print(f"  來源      : {p.source_image}")
        print(f"  分割      : {p.segmenter} @ {p.scale}x -> "
              f"{p.image_size[0]}x{p.image_size[1]}")
        print(f"  遮罩面積  : {p.mask_area_px2:.0f} px^2")
        print(f"  輪廓點數  : {p.n_contour_points}")
        print(f"  邊界框    : {p.bbox}")
        print(f"  預覽圖    : {os.path.join(d, 'preview.png')}  <- 先看這張確認輪廓對不對")
        return

    cfg = core.Config()
    if args.min_area is not None:
        cfg.mask_diff.min_blob_area_px2 = args.min_area

    golden_name = args.golden
    if args.auto_golden:
        # segmenter/scale 沒指定時 CLI 給的是 None (inspect_sample 會回退到
        # 該組標準品自己的設定)，但這裡還不知道要用哪一組，先用全域預設。
        probe = segment_one(args.image, args.segmenter or DEFAULT_SEGMENTER,
                            DEFAULT_SCALE if args.scale is None else args.scale,
                            args.click, not args.no_cache)
        golden_name, ranking = pick_best_golden(probe, method=args.method)
        print("[AutoGolden] 各組標準品的對位誤差 (小 = 像):")
        for nm, p90, err in ranking:
            print(f"  {nm:24s} {'失敗: ' + err if err else f'p90 = {p90:6.2f} px'}")
        if golden_name is None:
            raise SystemExit("[AutoGolden] 沒有任何一組標準品對得上，請確認是否已建檔。")
        print(f"[AutoGolden] 採用 '{golden_name}'")

    res = inspect_sample(args.image, golden_name, args.segmenter, args.scale,
                         args.click, args.method, cfg,
                         allow_mirror=args.allow_mirror, use_cache=not args.no_cache)
    save_results(res, args.out)
    print(build_report_text(res))


if __name__ == "__main__":
    main()
