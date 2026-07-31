"""
點擊式互動分割工具 (效果類似 SAM「點一下選區域」，但用傳統影像處理實作)。

流程:
  1. 選一張影像 -> 背景執行 mean-shift 濾波 (約 3~6 秒，會快取起來)
  2. 在畫面上點擊你要辨識瑕疵的區域 (例如米色陶瓷片) -> 立即用 flood fill
     從該點選取顏色相近且相連的區域 -> 畫出綠色輪廓框線
  3. 可調整「顏色容忍度」等參數重新點擊；滿意後另存輪廓/遮罩

執行:
    python segment_click_tool.py

核心分割邏輯在 interactive_segment.py，這裡只是操作介面。
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from interactive_segment import mean_shift_segment, segment_from_click
from main import draw_contour_overlay

CANVAS_W, CANVAS_H = 900, 700


class SegmentClickTool(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("點擊式互動分割工具 -- 點一下選出要辨識的區域")
        self.geometry("1280x820")

        self.image_path = tk.StringVar()
        self.status_var = tk.StringVar(value="請先選擇一張影像。")
        self.tolerance = tk.IntVar(value=8)
        self.use_grabcut = tk.BooleanVar(value=False)
        self.min_area = tk.IntVar(value=500)
        self.spatial_radius = tk.IntVar(value=12)
        self.color_radius = tk.IntVar(value=25)

        self.image_bgr = None       # 原始影像 (cv2, 已依 EXIF 校正方向)
        self.shifted_bgr = None     # mean-shift 濾波後的影像 (快取)
        self.display_scale = 1.0
        self.last_result = None
        self._busy = False

        self._build_layout()

    # ------------------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="影像檔案:", width=10).pack(side="left")
        ttk.Entry(top, textvariable=self.image_path).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(top, text="瀏覽", command=self._on_pick_image).pack(side="left")
        ttk.Button(top, text="另存輪廓/遮罩", command=self._on_save).pack(side="left", padx=(8, 0))

        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)

        panel = ttk.LabelFrame(body, text="參數")
        panel.pack(side="left", fill="y", padx=(0, 8))

        self._spin_row(panel, "顏色容忍度 tolerance (越大選越多)", self.tolerance, 1, 60, 1,
                       command=None)
        ttk.Checkbutton(panel, text="用 GrabCut 細修邊界 (較慢，邊界更貼合)",
                        variable=self.use_grabcut).pack(anchor="w", padx=8, pady=(8, 2))
        self._spin_row(panel, "最小面積 min_area (px^2)", self.min_area, 0, 1000000, 100,
                       command=None)

        ttk.Separator(panel, orient="horizontal").pack(fill="x", padx=8, pady=8)
        ttk.Label(panel, text="mean-shift 參數 (需要重新運算):").pack(anchor="w", padx=8)
        self._spin_row(panel, "spatial_radius", self.spatial_radius, 1, 50, 1, command=None)
        self._spin_row(panel, "color_radius", self.color_radius, 1, 100, 1, command=None)
        ttk.Button(panel, text="重新運算 mean-shift", command=self._recompute_meanshift).pack(
            anchor="w", padx=8, pady=(4, 8))

        self.info_label = ttk.Label(panel, text="", justify="left", wraplength=220)
        self.info_label.pack(anchor="w", padx=8, pady=12)

        right = ttk.LabelFrame(body, text="點擊畫面中你要辨識瑕疵的區域")
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(right, width=CANVAS_W, height=CANVAS_H, bg="#dddddd", cursor="cross")
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left")

    def _spin_row(self, parent, label, var, lo, hi, step, command):
        ttk.Label(parent, text=label).pack(anchor="w", padx=8, pady=(8, 0))
        spin = ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var, width=10)
        spin.pack(anchor="w", padx=8)

    # ------------------------------------------------------------------
    def _on_pick_image(self):
        path = filedialog.askopenfilename(
            title="選擇影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        self.image_path.set(path)
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("錯誤", f"無法讀取影像: {path}")
            return
        self.image_bgr = img
        self.shifted_bgr = None
        self.last_result = None
        self._show_image(img)
        self._recompute_meanshift()

    def _show_image(self, bgr_image):
        h, w = bgr_image.shape[:2]
        self.display_scale = min(CANVAS_W / w, CANVAS_H / h)
        disp_w, disp_h = max(1, int(w * self.display_scale)), max(1, int(h * self.display_scale))
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((disp_w, disp_h), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(width=disp_w, height=disp_h)

    def _recompute_meanshift(self):
        if self.image_bgr is None or self._busy:
            return
        self._busy = True
        self.status_var.set("正在計算 mean-shift 分割底圖，請稍候 (約幾秒)...")
        thread = threading.Thread(target=self._meanshift_worker, daemon=True)
        thread.start()

    def _meanshift_worker(self):
        try:
            shifted = mean_shift_segment(
                self.image_bgr,
                spatial_radius=int(self.spatial_radius.get()),
                color_radius=int(self.color_radius.get()),
            )
            self.after(0, self._on_meanshift_done, shifted, None)
        except Exception as e:
            self.after(0, self._on_meanshift_done, None, e)

    def _on_meanshift_done(self, shifted, error):
        self._busy = False
        if error is not None:
            self.status_var.set(f"mean-shift 運算失敗: {error}")
            return
        self.shifted_bgr = shifted
        self.status_var.set("mean-shift 完成，請點擊畫面中要辨識的區域。")

    # ------------------------------------------------------------------
    def _on_canvas_click(self, event):
        if self.image_bgr is None:
            messagebox.showerror("錯誤", "請先選擇影像。")
            return
        if self.shifted_bgr is None or self._busy:
            messagebox.showinfo("請稍候", "mean-shift 底圖尚未計算完成，請稍候再點擊。")
            return

        x = int(event.x / self.display_scale)
        y = int(event.y / self.display_scale)
        h, w = self.image_bgr.shape[:2]
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))

        try:
            result = segment_from_click(
                self.image_bgr, self.shifted_bgr, x, y,
                tolerance=int(self.tolerance.get()),
                use_grabcut=bool(self.use_grabcut.get()),
                min_area=float(self.min_area.get()),
            )
        except Exception as e:
            self.status_var.set(f"點擊 ({x},{y}) 選取失敗: {e}")
            self.info_label.config(text="請調整 tolerance 或換一個點重試。")
            return

        self.last_result = result
        area = cv2.contourArea(result.contour_raw)

        thickness = max(2, round(w / 500))
        vis = draw_contour_overlay(result.image, result.contour, color=(0, 255, 0),
                                    thickness=thickness)
        cv2.circle(vis, (x, y), thickness * 4, (0, 0, 255), -1)
        self._show_image(vis)

        self.status_var.set(f"已在 ({x},{y}) 選取區域。")
        self.info_label.config(
            text=f"輪廓點數: {len(result.contour)}\n面積: {area:.0f} px^2\n\n"
                 f"若選到範圍太大/太小，調整「顏色容忍度」後再點一次。"
        )

    def _on_save(self):
        if self.last_result is None:
            messagebox.showerror("錯誤", "目前沒有可儲存的選取結果，請先點擊選出區域。")
            return
        path = filedialog.asksaveasfilename(
            title="另存輪廓框線圖", defaultextension=".png",
            filetypes=[("PNG", "*.png")], initialfile="segment_overlay.png",
        )
        if not path:
            return

        vis = draw_contour_overlay(self.last_result.image, self.last_result.contour,
                                    color=(0, 255, 0), thickness=2)
        cv2.imwrite(path, vis)

        mask_path = os.path.splitext(path)[0] + "_mask.png"
        cv2.imwrite(mask_path, self.last_result.mask)

        self.status_var.set(f"已儲存: {path} 與 {mask_path}")


if __name__ == "__main__":
    app = SegmentClickTool()
    app.mainloop()
