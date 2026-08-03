"""
SAM2 分割核心 (取代原本的閾值/傳統影像處理分割)。

提供「點擊一下就分割出該物體」的能力，並把結果轉成與 main.py 後續流程
(ROI 選取 / 對齊 / 缺陷偵測 / 損耗計算) 相容的輪廓資料結構。

環境需求 (與專案其他部分不同，必須用 sam2 專屬環境):
    conda 環境: sam2  (Python 3.10 + torch 2.5.1+cu121 + sam2 套件)
    模型權重:   sam2.1_hiera_large.pt (約 898MB，不納入版控)

權重與 config 路徑會自動搜尋常見位置，也可以用環境變數覆寫:
    SAM2_CHECKPOINT=<權重.pt 路徑>
    SAM2_MODEL_CFG=<config yaml 名稱, 例如 configs/sam2.1/sam2.1_hiera_l.yaml>
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 影像載入 (處理手機照片的 EXIF 方向)
# ---------------------------------------------------------------------------

def load_image_bgr(path: str) -> np.ndarray:
    """
    讀取影像並套用 EXIF 方向資訊，回傳 BGR np.ndarray。

    為什麼需要這個: iPhone 拍的照片常帶有 EXIF Orientation 標籤 (例如橫拍時
    感光元件其實是直的，靠 EXIF 告訴檢視器要旋轉 90 度)。cv2.imread() 不會
    套用這個標籤，導致程式看到的影像方向與 Windows 檢視器/手機上看到的差 90 度，
    使用者依畫面點擊的座標就會對不上。這裡統一在載入時就把方向轉正，
    讓整條流程 (顯示、點擊座標、分割、輪廓) 都在同一個方向的座標系下。
    """
    from PIL import Image as _Image, ImageOps as _ImageOps

    try:
        pil_img = _ImageOps.exif_transpose(_Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        # 沒有 EXIF 或 PIL 讀不了時，退回一般讀取方式。
        # 不能直接用 cv2.imread(path) —— 它在 Windows 上路徑含中文會靜默回傳
        # None，這裡改用 imencode/frombuffer 繞過去，避免真正的錯誤原因被
        # 「無法讀取影像」這種語意不相關的訊息蓋掉。
        try:
            with open(path, "rb") as f:
                buf = np.frombuffer(f.read(), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except OSError:
            image = None
        if image is None:
            raise FileNotFoundError(f"無法讀取影像: {path}")
        return image


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------

# 依 checkpoint 檔名推斷該用哪一個 model config
_CKPT_TO_CFG = {
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
    "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
    "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
    "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
}

# 自動搜尋權重的候選位置 (由上而下優先)
_CKPT_SEARCH_PATHS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints"),
    os.path.expanduser("~/Desktop/segment-anything-2/checkpoints"),
    os.path.expanduser("~/segment-anything-2/checkpoints"),
]


def find_checkpoint() -> str:
    """依序搜尋常見位置找出 SAM2 權重檔，找不到就丟出明確的錯誤訊息。"""
    env_path = os.environ.get("SAM2_CHECKPOINT")
    if env_path:
        if not os.path.exists(env_path):
            raise FileNotFoundError(f"環境變數 SAM2_CHECKPOINT 指向的檔案不存在: {env_path}")
        return env_path

    for folder in _CKPT_SEARCH_PATHS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".pt") and "sam2" in name.lower():
                return os.path.join(folder, name)

    raise FileNotFoundError(
        "找不到 SAM2 權重檔 (*.pt)。請將權重放到以下任一位置，"
        "或設定環境變數 SAM2_CHECKPOINT 指向權重檔:\n  " +
        "\n  ".join(_CKPT_SEARCH_PATHS)
    )


def infer_model_cfg(checkpoint_path: str) -> str:
    """依 checkpoint 檔名推斷對應的 model config。"""
    env_cfg = os.environ.get("SAM2_MODEL_CFG")
    if env_cfg:
        return env_cfg

    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    if stem in _CKPT_TO_CFG:
        return _CKPT_TO_CFG[stem]

    raise ValueError(
        f"無法從權重檔名推斷 model config: {stem}\n"
        f"已知的對應: {list(_CKPT_TO_CFG)}\n"
        "請設定環境變數 SAM2_MODEL_CFG 指定 config 路徑。"
    )


@dataclass
class Sam2Config:
    checkpoint: Optional[str] = None   # None = 自動搜尋
    model_cfg: Optional[str] = None    # None = 依權重檔名推斷
    device: Optional[str] = None       # None = 有 CUDA 就用 cuda，否則 cpu
    # 點擊分割時 SAM2 會一次給出多個候選 mask，這裡決定預設挑哪一個:
    #   "best_score" = 挑模型自評分數最高者
    #   "largest"    = 挑面積最大者
    mask_selection: str = "best_score"
    # 過濾太小的分割結果 (像素^2)，避免誤點到雜訊小區塊
    min_area_px2: float = 1000.0


# ---------------------------------------------------------------------------
# 分割結果 (欄位與 main.PreprocessResult 相容，可直接餵給後續流程)
# ---------------------------------------------------------------------------

@dataclass
class SegmentResult:
    image: np.ndarray          # 原始影像 (BGR)
    gray: np.ndarray           # 灰階影像
    mask: np.ndarray           # 二值化遮罩 (0/255)，選取物體為 255
    contour: np.ndarray        # 外輪廓點座標, shape (N, 2), float64
    contour_raw: np.ndarray    # cv2.findContours 原始輸出, shape (N,1,2)
    score: float = 0.0         # SAM2 對這個 mask 的自評分數 (IoU 預測值)
    all_masks: list = field(default_factory=list)   # 所有候選 (mask, score)，供 UI 切換


# ---------------------------------------------------------------------------
# 分割器
# ---------------------------------------------------------------------------

class Sam2Segmenter:
    """
    包住 SAM2 image predictor。

    使用方式:
        seg = Sam2Segmenter()          # 這時還不會載入模型 (lazy)
        seg.set_image(bgr_image)       # 計算影像 embedding (較慢，約 0.5 秒)
        result = seg.segment_from_click(x, y)   # 每次點擊很快 (約 0.2 秒)

    set_image() 算出的 embedding 會保留在 predictor 內，
    因此同一張影像上多次點擊不需要重算 embedding。
    """

    def __init__(self, cfg: Sam2Config = None):
        self.cfg = cfg or Sam2Config()
        self._predictor = None
        self._image_bgr = None
        self._image_set = False

    # -- 模型載入 (lazy) ---------------------------------------------------

    @property
    def checkpoint(self) -> str:
        if self.cfg.checkpoint is None:
            self.cfg.checkpoint = find_checkpoint()
        return self.cfg.checkpoint

    @property
    def model_cfg(self) -> str:
        if self.cfg.model_cfg is None:
            self.cfg.model_cfg = infer_model_cfg(self.checkpoint)
        return self.cfg.model_cfg

    @property
    def device(self) -> str:
        if self.cfg.device is None:
            import torch
            self.cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.cfg.device

    def load_model(self):
        """實際載入 SAM2 模型 (約 2~3 秒)。重複呼叫不會重載。"""
        if self._predictor is not None:
            return self._predictor

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:
            raise ImportError(
                "無法匯入 sam2 套件。本專案的分割功能需要在 sam2 專屬環境下執行:\n"
                "  conda 環境: sam2 (Python 3.10 + torch 2.5.1+cu121)\n"
                f"原始錯誤: {e}"
            ) from e

        model = build_sam2(self.model_cfg, self.checkpoint, device=self.device)
        self._predictor = SAM2ImagePredictor(model)
        return self._predictor

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    # -- 影像 embedding ----------------------------------------------------

    def set_image(self, image_bgr: np.ndarray):
        """設定要分割的影像並計算 embedding。之後可對同一張影像多次點擊。"""
        predictor = self.load_model()
        self._image_bgr = image_bgr
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(rgb)
        self._image_set = True

    # -- 點擊分割 ----------------------------------------------------------

    def segment_from_click(self, x: int, y: int,
                            negative_points: list = None) -> SegmentResult:
        """
        以 (x, y) 為前景提示點做分割。

        negative_points: 可選的背景提示點 [(x, y), ...]，
                          用來告訴模型「這些位置不要被包含進來」，
                          在選取範圍過大時很有用。
        """
        if not self._image_set:
            raise RuntimeError("請先呼叫 set_image() 設定影像。")

        h, w = self._image_bgr.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"點擊座標超出影像範圍: ({x},{y})，影像大小 {w}x{h}")

        coords = [[int(x), int(y)]]
        labels = [1]
        for nx, ny in (negative_points or []):
            coords.append([int(nx), int(ny)])
            labels.append(0)

        masks, scores, _ = self._predictor.predict(
            point_coords=np.array(coords),
            point_labels=np.array(labels),
            multimask_output=True,
        )

        candidates = []
        for m, s in zip(masks, scores):
            binary = (m.astype(np.uint8) * 255)
            area = float(binary.sum() / 255.0)
            if area >= self.cfg.min_area_px2:
                candidates.append((binary, float(s), area))

        if not candidates:
            raise RuntimeError(
                f"分割結果都小於最小面積門檻 ({self.cfg.min_area_px2} px^2)，"
                "請換一個點擊位置，或調低 Sam2Config.min_area_px2。"
            )

        if self.cfg.mask_selection == "largest":
            best = max(candidates, key=lambda c: c[2])
        else:
            best = max(candidates, key=lambda c: c[1])

        return self._build_result(best[0], best[1],
                                   all_masks=[(c[0], c[1]) for c in candidates])

    def result_from_mask(self, mask: np.ndarray, score: float = 0.0) -> SegmentResult:
        """把外部給定的二值遮罩轉成 SegmentResult (供 UI 切換候選 mask 用)。"""
        return self._build_result(mask, score)

    def _build_result(self, mask: np.ndarray, score: float,
                       all_masks: list = None) -> SegmentResult:
        """從二值遮罩取出最大外輪廓，組成 SegmentResult。"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise RuntimeError("分割遮罩中找不到任何輪廓。")

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.cfg.min_area_px2:
            raise RuntimeError(
                f"分割出的輪廓面積過小 (< {self.cfg.min_area_px2} px^2)，請換個位置點擊。"
            )

        # 只保留最大連通區域，但「不要」填滿內部 ——
        # 填實心會把物體內部的裂痕/孔洞一起抹掉，那正是要偵測的缺陷。
        # 用外輪廓當範圍去 AND 原遮罩，內部的洞就完整保留下來。
        region = np.zeros_like(mask)
        cv2.drawContours(region, [largest], -1, 255, thickness=cv2.FILLED)
        clean_mask = cv2.bitwise_and(mask, region)

        gray = cv2.cvtColor(self._image_bgr, cv2.COLOR_BGR2GRAY)
        return SegmentResult(
            image=self._image_bgr,
            gray=gray,
            mask=clean_mask,
            contour=largest.reshape(-1, 2).astype(np.float64),
            contour_raw=largest,
            score=score,
            all_masks=all_masks or [],
        )


# ---------------------------------------------------------------------------
# 便利函式: 一行完成「載入影像 + 點擊分割」
# ---------------------------------------------------------------------------

_SHARED_SEGMENTER: Optional[Sam2Segmenter] = None


def get_shared_segmenter(cfg: Sam2Config = None) -> Sam2Segmenter:
    """取得共用的分割器實例，避免在同一個程序中重複載入模型。"""
    global _SHARED_SEGMENTER
    if _SHARED_SEGMENTER is None:
        _SHARED_SEGMENTER = Sam2Segmenter(cfg)
    return _SHARED_SEGMENTER


def segment_image_at(image_path_or_array, x: int, y: int,
                      cfg: Sam2Config = None) -> SegmentResult:
    """
    對單張影像的指定位置做一次點擊分割 (會使用共用分割器，避免重複載入模型)。

    image_path_or_array: 影像路徑，或已讀取的 BGR np.ndarray
    """
    if isinstance(image_path_or_array, str):
        image = load_image_bgr(image_path_or_array)
    else:
        image = image_path_or_array

    seg = get_shared_segmenter(cfg)
    seg.set_image(image)
    return seg.segment_from_click(x, y)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4:
        print("用法: python sam2_segment.py <image_path> <click_x> <click_y>")
        sys.exit(1)

    path, cx, cy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    result = segment_image_at(path, cx, cy)
    print(f"分割成功: 輪廓點數={len(result.contour)}, "
          f"面積={cv2.contourArea(result.contour_raw):.0f} px^2, score={result.score:.4f}")

    from main import draw_contour_overlay, imwrite_unicode
    vis = draw_contour_overlay(result.image, result.contour, color=(0, 255, 0), thickness=8)
    os.makedirs("output", exist_ok=True)
    out = "output/sam2_segment_debug.png"
    imwrite_unicode(out, vis)
    print(f"輪廓疊圖已存至 {out}")
