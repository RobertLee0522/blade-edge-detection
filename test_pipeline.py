"""
驗收測試腳本: 使用合成測試圖跑過完整 pipeline，檢查是否符合專案驗收標準:

1. 標準品 vs 完全相同的標準品 -> 損耗% 應接近 0%
2. 標準品 vs 有汙漬但輪廓完好的樣品 -> 損耗% 應接近 0% (驗證汙漬被排除)
3. 標準品 vs 輪廓有明顯缺角的樣品 -> 損耗% 應反映出合理數值 (明顯 > 0)
4. 對齊模組要能處理待測圖與標準圖之間有些微平移/旋轉/縮放差異
   (以 jittered_identical / jittered_chipped 驗證)
"""

from __future__ import annotations

import os

import synthetic_data
from main import run_pipeline

DATA_DIR = "test_data"
OUT_DIR = "output"

# 判定門檻。
# 損耗% 現在的定義是「缺損面積 / 標準品輪廓總面積」，合成缺角是半徑 22px 的半圓
# (約 760px²) 對上約 90500px² 的刀身，理論值約 0.4%，所以缺陷門檻設在 0.15%。
NEAR_ZERO_THRESHOLD = 0.05    # 損耗% 應低於此值才算「接近 0%」
DEFECT_MIN_THRESHOLD = 0.15   # 損耗% 應高於此值才算「反映出合理缺陷數值」


def _run_case(name, golden, sample, roi_rect, roi_path):
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    summary = run_pipeline(
        golden_path=golden, sample_path=sample, roi_path=roi_path,
        roi_rect=roi_rect, method="auto", out_path=out_path,
        title_prefix=f"[{name}] ",
        # 這些是合成測試圖 (單色背景 + 高對比)，用閾值分割即可，
        # 讓驗收測試不需要 GPU/SAM2 環境也能跑。真實照片請用 SAM2 分割。
        segmenter="threshold",
    )
    return summary


def main():
    paths = synthetic_data.generate_all(DATA_DIR)
    roi_rect = synthetic_data.suggested_roi_rect()
    roi_path = os.path.join("roi_defs", "synthetic_blade_roi.json")
    if os.path.exists(roi_path):
        os.remove(roi_path)  # 每次測試重新產生，避免沿用舊 ROI 定義

    golden = paths["golden.png"]

    results = {}
    print("=" * 70)
    print("驗收測試 1: 標準品 vs 完全相同的標準品 (預期損耗% 接近 0)")
    results["test1_identical"] = _run_case(
        "test1_identical", golden, paths["identical.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test1_identical']['loss_percent']:.3f}")

    print("=" * 70)
    print("驗收測試 2: 標準品 vs 有汙漬但輪廓完好的樣品 (預期損耗% 接近 0)")
    results["test2_stained"] = _run_case(
        "test2_stained", golden, paths["stained.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test2_stained']['loss_percent']:.3f}")

    print("=" * 70)
    print("驗收測試 3: 標準品 vs 輪廓有明顯缺角的樣品 (預期損耗% 明顯 > 0)")
    results["test3_chipped"] = _run_case(
        "test3_chipped", golden, paths["chipped.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test3_chipped']['loss_percent']:.3f}")

    print("=" * 70)
    print("驗收測試 4a: 對齊補償 - 標準品 vs 有平移/旋轉/縮放差異的相同樣品")
    results["test4a_jittered_identical"] = _run_case(
        "test4a_jittered_identical", golden, paths["jittered_identical.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test4a_jittered_identical']['loss_percent']:.3f}, "
          f"alignment residual = {results['test4a_jittered_identical']['alignment_residual_px']:.3f}px")

    print("=" * 70)
    print("驗收測試 4b: 對齊補償 - 標準品 vs 有平移/旋轉/縮放差異的缺角樣品")
    results["test4b_jittered_chipped"] = _run_case(
        "test4b_jittered_chipped", golden, paths["jittered_chipped.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test4b_jittered_chipped']['loss_percent']:.3f}, "
          f"alignment residual = {results['test4b_jittered_chipped']['alignment_residual_px']:.3f}px")

    print("=" * 70)
    print("驗收測試 4c: 對齊補償 - 標準品 vs 有平移/旋轉/縮放差異且有汙漬的樣品")
    results["test4c_jittered_stained"] = _run_case(
        "test4c_jittered_stained", golden, paths["jittered_stained.png"], roi_rect, roi_path)
    print(f"  -> loss% = {results['test4c_jittered_stained']['loss_percent']:.3f}")

    print("=" * 70)
    print("判定結果:")
    checks = [
        ("1. self-compare ~ 0%", results["test1_identical"]["loss_percent"] < NEAR_ZERO_THRESHOLD),
        ("2. stain excluded ~ 0%", results["test2_stained"]["loss_percent"] < NEAR_ZERO_THRESHOLD),
        ("3. chip detected > threshold", results["test3_chipped"]["loss_percent"] > DEFECT_MIN_THRESHOLD),
        ("4a. jitter + identical ~ 0%", results["test4a_jittered_identical"]["loss_percent"] < NEAR_ZERO_THRESHOLD),
        ("4b. jitter + chip detected > threshold", results["test4b_jittered_chipped"]["loss_percent"] > DEFECT_MIN_THRESHOLD),
        ("4c. jitter + stain excluded ~ 0%", results["test4c_jittered_stained"]["loss_percent"] < NEAR_ZERO_THRESHOLD),
    ]

    all_pass = True
    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {label}")

    print("=" * 70)
    print("全部通過" if all_pass else "有測試未通過，請檢視上方數值並調整 config.py 參數")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
