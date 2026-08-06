"""
回歸測試: 內部孔洞要有影像證據才算缺陷。

背景 —— 實測 (S__119955465 對 S__119955466) 發現 SAM2 在其中一張照片的遮罩裡
產生了 73 個假孔洞 (共 924 px^2)，另一張是 0 個。遮罩相減把「樣品遮罩內部的洞」
一律當成缺料，於是最大的那兩個 (100 / 162 px^2) 變成回報出來的
`crack_or_hole` 與 `chip`，但去原始照片上看那兩個位置是乾淨的陶瓷面。

現有的三道門檻都攔不住它，而且方向是反的:
  - min_blob_area_px2  只擋得住零碎小點 (那 73 個洞的中位數面積是 3 px^2)
  - min_thickness_k    拒絕「比容差還薄」的東西，但真裂痕正好又薄又長，
                       這兩塊假洞反而厚達 2.4 倍容差，大搖大擺通過
  - restrict_to_roi    只是剛好把它排除在偵測範圍外，換個 ROI 就會變成假 NG

真正的分界是「有沒有影像證據」: 真的裂痕/孔洞在照片上是暗的 (縫隙會產生陰影)，
分割雜訊造成的假洞則落在亮度均勻的表面上，跟周圍沒有兩樣。

這個測試用合成資料把兩種情況並排:
  A 真裂痕 —— 樣品遮罩有洞，且樣品影像在該處明顯較暗   -> 必須被回報
  B 假孔洞 —— 樣品遮罩有洞，但樣品影像在該處與周圍相同 -> 不可被回報

執行: python test_hole_evidence.py
"""

from __future__ import annotations

import cv2
import numpy as np

import main as core

# 合成畫布與物體
H, W = 500, 400
BODY = (60, 60, 280, 380)          # x, y, w, h
BASE_GRAY = 170                    # 陶瓷表面亮度
CRACK_GRAY = 85                    # 真裂痕在照片上的亮度 (縫隙陰影)

# A: 真裂痕 (細長、影像上是暗的)
CRACK_CENTER = (150, 180)
CRACK_SIZE = (46, 6)               # 長 x 寬
CRACK_ANGLE = 20

# B: 假孔洞 (圓鈍、影像上與周圍相同) —— 尺寸比照實際踩到的那顆 (94 px^2, 最粗 8 px)
FAKE_CENTER = (240, 330)
FAKE_AXES = (6, 5)


class _Stub:
    """detect_defects_by_mask_diff 需要的最小介面。"""

    def __init__(self, mask, image):
        self.mask = mask
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        self.contour_raw = c
        self.contour = c.reshape(-1, 2).astype(np.float64)


def _surface(rng):
    """帶輕微雜訊的均勻陶瓷表面 (兩張照片用不同的雜訊實現，模擬兩次拍攝)。"""
    img = np.full((H, W, 3), BASE_GRAY, np.uint8)
    noise = rng.normal(0, 3.0, (H, W, 1))
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def _body_mask():
    m = np.zeros((H, W), np.uint8)
    x, y, w, h = BODY
    cv2.rectangle(m, (x, y), (x + w, y + h), 255, cv2.FILLED)
    return m


def _crack_mask():
    m = np.zeros((H, W), np.uint8)
    box = (CRACK_CENTER, CRACK_SIZE, CRACK_ANGLE)
    cv2.fillPoly(m, [cv2.boxPoints(box).round().astype(np.int32)], 255)
    return m


def _fake_hole_mask():
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, FAKE_CENTER, FAKE_AXES, 0, 0, 360, 255, cv2.FILLED)
    return m


def build_case():
    """回傳 (標準品, 樣品, 真裂痕遮罩, 假孔洞遮罩)。"""
    rng = np.random.default_rng(20260806)

    golden_mask = _body_mask()
    golden_img = _surface(rng)

    crack = _crack_mask()
    fake = _fake_hole_mask()

    # 樣品遮罩: 本體挖掉兩個洞
    sample_mask = cv2.bitwise_and(golden_mask, cv2.bitwise_not(
        cv2.bitwise_or(crack, fake)))

    # 樣品影像: 只有真裂痕那處變暗; 假孔洞那處與周圍完全相同 (分割雜訊)
    sample_img = _surface(rng)
    sample_img[crack > 0] = (CRACK_GRAY, CRACK_GRAY, CRACK_GRAY)

    return _Stub(golden_mask, golden_img), _Stub(sample_mask, sample_img), crack, fake


def _hit(blobs, mask, pad):
    """blobs 之中，形心落在 mask 上的那一個。"""
    for b in blobs:
        x, y = int(round(b.centroid[0] - pad)), int(round(b.centroid[1] - pad))
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]:
            return b
    return None


def main():
    golden, sample, crack, fake = build_case()

    diff = core.detect_defects_by_mask_diff(
        golden, sample, np.eye(3)[:2], roi=None, alignment_residual_px=1.0)
    pad = diff.pad

    reported = diff.missing_blobs
    excluded = [b for b in diff.blobs
                if b.kind == "missing" and b not in reported]

    print("=" * 70)
    print("內部孔洞的影像證據測試")
    print("=" * 70)
    print(f"  容差 tol            : {diff.tolerance_px:.2f} px")
    print(f"  回報為缺陷的區塊    : {len(reported)}")
    print(f"  被排除的區塊        : {len(excluded)}")
    for b in diff.blobs:
        if b.kind != "missing":
            continue
        flags = [n for n, v in (("borderline", b.borderline),
                                ("out_of_scope", b.out_of_scope),
                                ("no_evidence", getattr(b, "no_evidence", False)))
                 if v]
        print("    %-14s area %6.0f  最粗 %5.2f  最長 %4.0f  %s"
              % (b.category, b.area_px2, b.max_thickness_px, b.length_px,
                 ("排除: " + ",".join(flags)) if flags else "-> 回報為缺陷"))

    real = _hit(reported, crack, pad)
    fake_reported = _hit(reported, fake, pad)
    fake_any = _hit([b for b in diff.blobs if b.kind == "missing"], fake, pad)

    checks = [
        ("A 真裂痕 (影像上是暗的) 必須被回報成缺陷", real is not None),
        ("B 假孔洞 (影像上與周圍相同) 不可被回報成缺陷", fake_reported is None),
        ("B 假孔洞仍要留在報告裡 (資訊不消失)", fake_any is not None),
        ("B 的排除理由是「沒有影像證據」而非厚度/範圍",
         fake_any is not None and getattr(fake_any, "no_evidence", False)),
    ]

    print("-" * 70)
    ok = True
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
        ok = ok and passed
    print("=" * 70)
    print("全部通過" if ok else "有測試未通過")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
