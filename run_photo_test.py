"""
實拍照片測試: IMG_5544 (標準品) vs IMG_5545 (瑕疵品)。

分割預設用 **SAM2** (sam2_ultralytics，SAM 2.1 hiera-large，CPU 約 40 秒/張)，
之後的對齊/缺陷偵測/損耗% 完全沿用 main.py 既有流程。
加 --segmenter color 可改用 color_segment 的 LAB 暖色門檻分割做對照。

用法:
    python run_photo_test.py                    # SAM2 分割 (預設)
    python run_photo_test.py --segmenter color  # 彩色門檻分割 (不需要模型)

輸出 (檔名會帶分割方式):
  output/IMG_5544_vs_5545_<seg>.png          main.visualize_result 的輪廓疊圖
  output/IMG_5544_vs_5545_<seg>_photo.png    直接畫在照片上的缺陷標註
  output/IMG_5544_vs_5545_<seg>_seg.png      兩張照片的分割結果 (檢查分割有沒有選對)
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

import main
from color_segment import segment_ceramic

GOLDEN = "test_data/golden_IMG_5544.jpg"
SAMPLE = "test_data/sample_IMG_5545.jpg"
# ROI 預設區域 (縮放 0.25 後的座標)。可用 --roi 切換:
#   wave = 陶瓷片與治具交界的波浪工作邊
#   left = 左上斜邊 (瑕疵品的缺角與裂紋就在這一段)
ROI_PRESETS = {
    "wave": (200, 280, 290, 390),
    "left": (30, 90, 345, 500),
}
# 幾何比對的工作解析度 (原圖 3024x4032 的 1/4)。SAM2 分割仍在原圖解析度進行。
WORK_SCALE = 0.25
# SAM2 提示點: 點在陶瓷片上 (原圖座標)
GOLDEN_CLICK = (1000, 1600)
SAMPLE_CLICK = (700, 1500)
# SAM2 排除點 (相當於 GUI 的右鍵): 標準品那張會把底部圓形凸耳多框一小塊進來，
# 那不是陶瓷片，會在凸耳處誘發假缺陷，用一個背景點把它排掉。
GOLDEN_EXCLUDE = [(1480, 2620)]
SAMPLE_EXCLUDE = []


ORANGE = (0, 140, 255)


def _banner(vis, lines, origin=(16, 16), scale=0.62, line_h=30, pad=12):
    """在左上角壓一塊半透明黑底再寫字，避免白牆背景上看不清楚。"""
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t in lines]
    x0, y0 = origin
    w = max(widths) + 2 * pad
    h = len(lines) * line_h + 2 * pad - 8
    overlay = vis.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, vis, 0.45, 0, vis)
    for i, text in enumerate(lines):
        cv2.putText(vis, text, (x0 + pad, y0 + pad + 16 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def annotate_photo(golden_result, defect, loss, align_residual, out_path,
                   method="pca_icp", upscale=2.0):
    """把偵測結果直接畫在標準品照片上，比抽象的線圖更容易判讀。"""
    vis = cv2.resize(golden_result.image, None, fx=upscale, fy=upscale,
                     interpolation=cv2.INTER_CUBIC)

    g_pts = (defect.golden_roi_pts * upscale).astype(np.int32)
    s_pts = (defect.sample_matched_pts * upscale).astype(np.int32)
    cv2.polylines(vis, [g_pts], False, (0, 220, 0), 3, cv2.LINE_AA)
    cv2.polylines(vis, [s_pts], False, (0, 0, 255), 3, cv2.LINE_AA)

    # 缺陷編號標在輪廓外側 (沿法向量往外推)，避免蓋住缺陷本身或互相重疊
    _, normals = main.compute_tangents_normals(defect.golden_roi_pts)
    for i, seg in enumerate(defect.defect_segments, 1):
        pts = g_pts[seg.local_start:seg.local_end + 1]
        cv2.polylines(vis, [pts], False, ORANGE, 9, cv2.LINE_AA)
        mid = (seg.local_start + seg.local_end) // 2
        anchor = defect.golden_roi_pts[mid]
        label_pt = (anchor + normals[mid] * 58) * upscale
        cx, cy = int(label_pt[0]), int(label_pt[1])
        cv2.line(vis, tuple((anchor * upscale).astype(int)), (cx, cy), ORANGE, 2, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 20, ORANGE, -1)
        cv2.putText(vis, str(i), (cx - 8, cy + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)

    lines = [
        f"Loss = {loss.loss_percent:.2f}%  (method={loss.method})",
        f"defect segments: {loss.n_defect_segments},  total area {loss.total_defect_area_px2:.0f} px^2",
        f"alignment: {method}, residual {align_residual:.2f} px",
        "green = golden edge   red = sample edge (aligned)   orange = defect",
        "",
    ] + [f"#{i}  max dev {s.max_deviation_px:5.2f} px,  arc {s.arc_length_px:5.1f} px,"
         f"  area {s.area_px2:6.1f} px^2"
         for i, s in enumerate(defect.defect_segments, 1)]
    _banner(vis, lines)

    main.imwrite_unicode(out_path, vis)
    return out_path


def save_segmentation_check(golden_result, sample_result, out_path):
    panels = []
    for res, label in ((golden_result, "GOLDEN IMG_5544"), (sample_result, "SAMPLE IMG_5545")):
        vis = res.image.copy()
        cv2.drawContours(vis, [res.contour_raw], -1, (0, 255, 0), 2)
        cv2.putText(vis, label, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vis, label, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        panels.append(vis)
    h = min(p.shape[0] for p in panels)
    panels = [p[:h] for p in panels]
    main.imwrite_unicode(out_path, np.hstack(panels))
    return out_path


def segment_pair(segmenter: str):
    """回傳 (golden_result, sample_result)，兩者都已在 WORK_SCALE 的座標系下。"""
    if segmenter == "sam2":
        from sam2_ultralytics import Sam2UltralyticsSegmenter
        seg = Sam2UltralyticsSegmenter()
        print(f"[SAM2] checkpoint={seg.checkpoint} (SAM 2.1 hiera-large)")
        golden = seg.segment_from_click(GOLDEN, *GOLDEN_CLICK,
                                        exclude_points=GOLDEN_EXCLUDE, work_scale=WORK_SCALE)
        print(f"[SAM2] {os.path.basename(GOLDEN)}: 點擊 {GOLDEN_CLICK} -> 完成")
        sample = seg.segment_from_click(SAMPLE, *SAMPLE_CLICK,
                                        exclude_points=SAMPLE_EXCLUDE, work_scale=WORK_SCALE)
        print(f"[SAM2] {os.path.basename(SAMPLE)}: 點擊 {SAMPLE_CLICK} -> 完成")
        return golden, sample
    if segmenter == "color":
        return segment_ceramic(GOLDEN, scale=WORK_SCALE), segment_ceramic(SAMPLE, scale=WORK_SCALE)
    raise ValueError(f"未知的 segmenter: {segmenter} (可用: sam2 / color)")


def run(segmenter: str = "sam2", roi_name: str = "wave"):
    os.makedirs("output", exist_ok=True)
    roi_rect = ROI_PRESETS[roi_name]
    stem = f"output/IMG_5544_vs_5545_{segmenter}_{roi_name}"

    golden, sample = segment_pair(segmenter)
    print(f"[Segment] golden 輪廓點數={len(golden.contour)}, "
          f"面積={cv2.contourArea(golden.contour_raw):.0f}px^2")
    print(f"[Segment] sample 輪廓點數={len(sample.contour)}, "
          f"面積={cv2.contourArea(sample.contour_raw):.0f}px^2")
    save_segmentation_check(golden, sample, f"{stem}_seg.png")

    summary = main.run_pipeline(
        GOLDEN, SAMPLE, roi_rect=roi_rect,
        out_path=f"{stem}.png",
        golden_result=golden, sample_result=sample,
        title_prefix=f"IMG_5544 (golden) vs IMG_5545 (sample), seg={segmenter}, roi={roi_name} - ",
    )

    # 重跑一次幾何比對，取得畫照片標註需要的 defect/loss 物件
    align, _ = main.compare_and_align(
        sample.gray, golden.gray, sample.mask, golden.mask,
        sample.contour, golden.contour, main.DEFAULT_CONFIG.alignment, method="auto",
    )
    aligned = main.transform_points(sample.contour, align.matrix)
    roi = main.create_roi_from_rect(golden.contour, roi_rect,
                                    (golden.image.shape[1], golden.image.shape[0]))
    defect = main.detect_defects(golden.contour, aligned, roi)
    loss = main.compute_loss_percent(defect)
    annotate_photo(golden, defect, loss, align.residual, f"{stem}_photo.png",
                   method=align.method)

    print("\n=== 缺陷區段 ===")
    for i, seg in enumerate(defect.defect_segments, 1):
        print(f"  #{i}: 弧長 {seg.arc_length_px:6.1f}px, "
              f"面積 {seg.area_px2:7.1f}px^2, 最大偏差 {seg.max_deviation_px:5.2f}px")
    print("\n=== 結果摘要 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="實拍照片缺陷比對測試")
    parser.add_argument("--segmenter", choices=["sam2", "color"], default="sam2",
                        help="分割方式: sam2 (預設) / color (LAB 暖色門檻，不需模型)")
    parser.add_argument("--roi", choices=list(ROI_PRESETS), default="wave",
                        help="比對區域: wave (波浪工作邊) / left (左上斜邊，瑕疵所在)")
    args = parser.parse_args()
    run(args.segmenter, args.roi)
