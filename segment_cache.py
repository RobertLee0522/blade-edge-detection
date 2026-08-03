"""
分割結果快取。

為什麼需要: 標準品(golden)是固定的，同一張照片每次跑都重新做一次 SAM2 分割
既慢又沒必要，而且 SAM2 對同一個點擊不保證給出完全一樣的 mask，
重算反而會讓「這次的輪廓」和「上次看到的輪廓」不一致。

快取的東西 = 邊框資訊本身: mask + 輪廓點 + score。
影像本體不存 (直接從原檔重讀就好)，只存算出來的幾何。

快取鍵 = 影像檔絕對路徑 + mtime + 檔案大小 + 分割方式 + 額外參數(點擊座標...)。
所以「換了圖」或「改了圖」或「換分割器」都會自動失效，不會拿到舊的錯結果。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "segments")


def _imread_unicode(path: str):
    """cv2.imread 在路徑含中文時會靜默回傳 None，這裡繞過去。"""
    try:
        with open(path, "rb") as f:
            buf = np.frombuffer(f.read(), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


@dataclass
class CachedSegmentResult:
    """
    與 sam2_segment.SegmentResult / main.PreprocessResult 欄位相容 (鴨子型別)，
    下游的 run_pipeline / visualize_result 直接吃這個物件即可。
    """
    image: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    contour: np.ndarray
    contour_raw: np.ndarray
    score: float = 0.0
    all_masks: list = field(default_factory=list)
    from_cache: bool = True


# ---------------------------------------------------------------------------
# 快取鍵
# ---------------------------------------------------------------------------

def image_fingerprint(image_path: str) -> str:
    """用路徑 + mtime + 檔案大小當影像指紋 (不必讀整個檔，夠快也夠準)。"""
    p = os.path.abspath(image_path)
    try:
        st = os.stat(p)
        stamp = f"{p}|{st.st_mtime_ns}|{st.st_size}"
    except OSError:
        stamp = p
    return hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:16]


def make_key(image_path: str, segmenter: str, extra: str = "") -> str:
    """完整快取鍵。extra 用來塞會影響結果的參數 (點擊座標、依附的 golden 鍵...)。"""
    raw = f"{image_fingerprint(image_path)}|{segmenter}|{extra}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _paths(key: str):
    return (os.path.join(CACHE_DIR, key + ".npz"),
            os.path.join(CACHE_DIR, key + ".json"))


# ---------------------------------------------------------------------------
# 讀寫
# ---------------------------------------------------------------------------

def load(key: str, image_path: str) -> Optional[CachedSegmentResult]:
    """命中回傳 CachedSegmentResult，沒命中或壞掉回傳 None (絕不丟例外)。"""
    npz_path, _ = _paths(key)
    if not os.path.exists(npz_path):
        return None
    try:
        data = np.load(npz_path, allow_pickle=False)
        mask_png = data["mask_png"]
        mask = cv2.imdecode(mask_png, cv2.IMREAD_GRAYSCALE)
        contour = data["contour"].astype(np.float64)
        score = float(data["score"])
        if mask is None or contour.size == 0:
            return None

        image = _imread_unicode(image_path)
        if image is None:
            return None
        if image.shape[:2] != mask.shape[:2]:
            # 分割常在縮小過的工作解析度上做 (原圖 4032x3024 跑 ICP 太慢)，
            # 所以尺寸不同是正常的 —— 只要長寬比一致就把影像縮到遮罩的尺寸。
            ih, iw = image.shape[:2]
            mh, mw = mask.shape[:2]
            if mh < 1 or mw < 1 or abs((iw / ih) - (mw / mh)) > 0.02:
                return None      # 長寬比都對不上，這份快取不是這張圖的
            image = cv2.resize(image, (mw, mh), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contour_raw = contour.reshape(-1, 1, 2).round().astype(np.int32)
        return CachedSegmentResult(
            image=image, gray=gray, mask=mask,
            contour=contour, contour_raw=contour_raw, score=score,
        )
    except Exception:
        return None


def save(key: str, result, image_path: str, segmenter: str = "", note: str = "") -> Optional[str]:
    """把分割結果寫進快取。失敗只印警告，不影響主流程。"""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        npz_path, meta_path = _paths(key)

        mask = np.asarray(result.mask, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", mask)
        if not ok:
            return None
        contour = np.asarray(result.contour, dtype=np.float32)

        np.savez_compressed(npz_path, mask_png=buf,
                            contour=contour,
                            score=np.float32(getattr(result, "score", 0.0)))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "image_path": os.path.abspath(image_path),
                "segmenter": segmenter,
                "note": note,
                "n_contour_points": int(len(contour)),
                "mask_area_px2": int(np.count_nonzero(mask)),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, ensure_ascii=False, indent=2)
        return npz_path
    except Exception as e:
        print(f"[Cache] 寫入快取失敗 (不影響結果): {e}")
        return None


def entries() -> List[dict]:
    """列出快取內容 (給 --cache-info 用)。"""
    if not os.path.isdir(CACHE_DIR):
        return []
    out = []
    for name in sorted(os.listdir(CACHE_DIR)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(CACHE_DIR, name), "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["key"] = name[:-5]
            out.append(meta)
        except Exception:
            continue
    return out


def clear() -> int:
    """清空快取，回傳刪掉的檔案數。"""
    if not os.path.isdir(CACHE_DIR):
        return 0
    n = 0
    for name in os.listdir(CACHE_DIR):
        if name.endswith((".npz", ".json")):
            try:
                os.remove(os.path.join(CACHE_DIR, name))
                n += 1
            except OSError:
                pass
    return n
