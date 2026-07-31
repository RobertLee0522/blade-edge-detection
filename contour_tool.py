"""
輪廓框線圖工具 (pipeline 第一步)。

在做 ROI/對齊/比對之前，先確保「輪廓擷取」這一步在你的實際照片上是準確的:
選一張影像 -> 即時調整前處理參數 (二值化方式/明暗極性/雜訊過濾) ->
畫出偵測到的輪廓框線 (綠線) -> 存成圖檔。

執行:
    python contour_tool.py

核心邏輯完全沿用 main.py 的 extract_contour() / draw_contour_overlay()，
這裡只是加一層可以即時調參數看效果的操作介面。
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from main import PreprocessConfig, extract_contour, draw_contour_overlay

CANVAS_W, CANVAS_H = 900, 600


class ContourTool(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("輪廓框線圖工具 -- 步驟1: 前處理與輪廓擷取")
        self.geometry("1280x760")

        self.image_path = tk.StringVar()
        self.status_var = tk.StringVar(value="請選擇一張影像開始。")

        self.invert_binary = tk.BooleanVar(value=True)
        self.threshold_method = tk.StringVar(value="otsu")
        self.blur_kernel = tk.IntVar(value=5)
        self.morph_kernel = tk.IntVar(value=5)
        self.min_contour_area = tk.IntVar(value=500)

        self.canvas_scale = 1.0
        self.photo = None
        self.last_result = None

        self._build_layout()

    # ------------------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="影像檔案:", width=10).pack(side="left")
        ttk.Entry(top, textvariable=self.image_path).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(top, text="瀏覽", command=self._on_pick_image).pack(side="left")
        ttk.Button(top, text="另存輪廓圖", command=self._on_save).pack(side="left", padx=(8, 0))

        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)

        # --- 左側: 參數控制面板 ---
        panel = ttk.LabelFrame(body, text="前處理參數 (可即時調整，馬上看輪廓結果)")
        panel.pack(side="left", fill="y", padx=(0, 8))

        ttk.Checkbutton(
            panel, text="物體比背景暗 (invert_binary)",
            variable=self.invert_binary, command=self._recompute,
        ).pack(anchor="w", padx=8, pady=(8, 2))

        ttk.Label(panel, text="二值化方法:").pack(anchor="w", padx=8, pady=(8, 0))
        method_row = ttk.Frame(panel)
        method_row.pack(anchor="w", padx=8)
        ttk.Radiobutton(method_row, text="Otsu", value="otsu",
                        variable=self.threshold_method, command=self._recompute).pack(side="left")
        ttk.Radiobutton(method_row, text="Adaptive", value="adaptive",
                        variable=self.threshold_method, command=self._recompute).pack(side="left")

        self._spin_row(panel, "模糊核 blur_kernel (奇數)", self.blur_kernel, 1, 31, 2)
        self._spin_row(panel, "形態學核 morph_kernel (奇數)", self.morph_kernel, 1, 31, 2)
        self._spin_row(panel, "最小輪廓面積 min_contour_area", self.min_contour_area, 0, 100000, 50)

        self.info_label = ttk.Label(panel, text="", justify="left", wraplength=220)
        self.info_label.pack(anchor="w", padx=8, pady=12)

        # --- 右側: 輪廓預覽畫布 ---
        right = ttk.LabelFrame(body, text="輪廓預覽 (綠線 = 偵測到的外輪廓)")
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(right, width=CANVAS_W, height=CANVAS_H, bg="#dddddd")
        self.canvas.pack(padx=6, pady=6)

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left")

    def _spin_row(self, parent, label, var, lo, hi, step):
        ttk.Label(parent, text=label).pack(anchor="w", padx=8, pady=(8, 0))
        spin = ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var,
                            width=10, command=self._recompute)
        spin.pack(anchor="w", padx=8)
        spin.bind("<Return>", lambda e: self._recompute())
        spin.bind("<FocusOut>", lambda e: self._recompute())

    # ------------------------------------------------------------------
    def _on_pick_image(self):
        path = filedialog.askopenfilename(
            title="選擇影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        self.image_path.set(path)
        self._recompute()

    def _current_config(self) -> PreprocessConfig:
        return PreprocessConfig(
            blur_kernel=int(self.blur_kernel.get()),
            threshold_method=self.threshold_method.get(),
            invert_binary=bool(self.invert_binary.get()),
            morph_kernel=int(self.morph_kernel.get()),
            min_contour_area=float(self.min_contour_area.get()),
        )

    def _recompute(self):
        # 注意: 一定要先在「原始解析度」的影像上畫輪廓線 (cv2.drawContours)，
        # 再整張縮小顯示。cv2.findContours 用 CHAIN_APPROX_NONE 回傳的是逐像素
        # 的密集點 (數萬點)；若反過來先把影像縮小、再用 PIL 把這些原始密集點
        # 逐一連線畫上去，會因為多個原始像素被壓縮到同一個顯示像素、加上點與
        # 點之間的鋸齒走位順序，畫出完全失真的雜訊狀鋸齒線，不能反映真實輪廓。
        path = self.image_path.get().strip()
        if not path or not os.path.exists(path):
            return

        try:
            result = extract_contour(path, self._current_config())
            self.last_result = result
            thickness = max(2, round(result.image.shape[1] / 500))
            vis_bgr = draw_contour_overlay(result.image, result.contour,
                                            color=(0, 220, 0), thickness=thickness)
            base_img = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))

            area = cv2.contourArea(result.contour_raw)
            self.status_var.set(f"輪廓擷取成功: {path}")
            self.info_label.config(
                text=f"輪廓點數: {len(result.contour)}\n輪廓面積: {area:.0f} px^2\n\n"
                     f"若輪廓幾乎涵蓋整張影像或抓不到形狀，先切換「物體比背景暗」勾選框。"
            )
        except Exception as e:
            self.last_result = None
            self.status_var.set(f"輪廓擷取失敗: {e}")
            self.info_label.config(text="請調整參數後重試 (最常見原因: invert_binary 極性錯誤)。")
            try:
                base_img = Image.open(path).convert("RGB")
            except Exception as e2:
                messagebox.showerror("錯誤", f"無法讀取影像: {e2}")
                return

        w, h = base_img.size
        scale = min(CANVAS_W / w, CANVAS_H / h)
        disp = base_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        self.canvas_scale = scale

        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(width=disp.width, height=disp.height)

    def _on_save(self):
        if self.last_result is None:
            messagebox.showerror("錯誤", "目前沒有可儲存的輪廓結果，請先成功載入並偵測輪廓。")
            return
        path = filedialog.asksaveasfilename(
            title="另存輪廓框線圖", defaultextension=".png",
            filetypes=[("PNG", "*.png")], initialfile="contour_overlay.png",
        )
        if not path:
            return

        vis = draw_contour_overlay(self.last_result.image, self.last_result.contour,
                                    color=(0, 255, 0), thickness=2)
        cv2.imwrite(path, vis)
        self.status_var.set(f"已儲存輪廓框線圖: {path}")


if __name__ == "__main__":
    app = ContourTool()
    app.mainloop()
