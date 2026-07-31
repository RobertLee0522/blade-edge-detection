"""
陶瓷刀刃缺角/裂痕影像比對檢測 -- 桌面 GUI (Tkinter)。

提供最基本的「輸入 -> 輸出」操作介面，包住 main.py 的 run_pipeline():
  輸入: 標準品影像、待測樣品影像、ROI (在畫面上拖曳框選，或載入既有 json)
  輸出: 損耗% 數字、對齊方法/殘差、視覺化疊圖 (直接顯示在視窗內)

執行:
    python gui.py

僅使用標準函式庫 (tkinter) + Pillow 顯示影像縮圖，核心運算邏輯完全沿用
main.py，不重複實作。
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from main import (
    DEFAULT_CONFIG, extract_contour, draw_contour_overlay, create_roi_from_rect,
    RoiDefinition, run_pipeline,
)

GOLDEN_CANVAS_W, GOLDEN_CANVAS_H = 620, 380
RESULT_CANVAS_W, RESULT_CANVAS_H = 820, 410


def load_fitted(path: str, max_w: int, max_h: int):
    """讀取影像並縮放至畫布大小內 (保持長寬比)，回傳 (PIL.Image 原圖, 縮放後 PIL.Image, scale)。"""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(max_w / w, max_h / h)
    disp = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img, disp, scale


class BladeInspectorGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("陶瓷刀刃缺角/裂痕影像比對檢測")
        self.geometry("1480x900")

        self.golden_path = tk.StringVar()
        self.sample_path = tk.StringVar()
        self.roi_path = tk.StringVar(value="roi_defs/blade_roi.json")
        self.out_path = tk.StringVar(value="output/result.png")
        self.method_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value="請先選擇標準品影像，並在下方畫面框選比對區域 (ROI)。")

        self.golden_scale = 1.0
        self.golden_photo = None
        self.roi_rect_canvas_id = None
        self.roi_rect_original = None   # (x, y, w, h) 原始像素座標
        self._drag_start = None

        self.result_photo = None
        self._running = False

        self._build_layout()

    # ------------------------------------------------------------------
    # UI 佈局
    # ------------------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")

        self._file_row(top, "標準品影像 (golden):", self.golden_path, self._on_pick_golden, row=0)
        self._file_row(top, "待測樣品影像 (sample):", self.sample_path, self._on_pick_sample, row=1)

        roi_row = ttk.Frame(top)
        roi_row.grid(row=2, column=0, columnspan=3, sticky="we", pady=(4, 0))
        ttk.Label(roi_row, text="ROI 定義檔 (.json):", width=20).pack(side="left")
        ttk.Entry(roi_row, textvariable=self.roi_path).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(roi_row, text="瀏覽", command=self._on_pick_roi_path).pack(side="left")
        ttk.Button(roi_row, text="載入既有 ROI", command=self._on_load_roi).pack(side="left", padx=(4, 0))

        opt_row = ttk.Frame(top)
        opt_row.grid(row=3, column=0, columnspan=3, sticky="we", pady=(4, 0))
        ttk.Label(opt_row, text="對齊方法:").pack(side="left")
        ttk.Combobox(opt_row, textvariable=self.method_var, values=["auto", "orb", "icp"],
                     width=8, state="readonly").pack(side="left", padx=(4, 16))
        ttk.Label(opt_row, text="輸出圖檔路徑:").pack(side="left")
        ttk.Entry(opt_row, textvariable=self.out_path, width=30).pack(side="left", padx=4)
        ttk.Button(opt_row, text="瀏覽", command=self._on_pick_out_path).pack(side="left")

        top.columnconfigure(1, weight=1)

        # --- 中段: 左邊 ROI 框選畫布 / 右邊結果畫布 ---
        mid = ttk.Frame(self, padding=8)
        mid.pack(fill="both", expand=True)

        left = ttk.LabelFrame(mid, text="標準品影像 -- 拖曳滑鼠框選比對區域 (ROI)")
        left.pack(side="left", fill="both", padx=(0, 8))
        self.golden_canvas = tk.Canvas(left, width=GOLDEN_CANVAS_W, height=GOLDEN_CANVAS_H,
                                        bg="#dddddd", cursor="cross")
        self.golden_canvas.pack(padx=6, pady=6)
        self.golden_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.golden_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.golden_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        right = ttk.LabelFrame(mid, text="比對結果")
        right.pack(side="left", fill="both", expand=True)
        self.result_canvas = tk.Canvas(right, width=RESULT_CANVAS_W, height=RESULT_CANVAS_H, bg="white")
        self.result_canvas.pack(padx=6, pady=6)

        info = ttk.Frame(right)
        info.pack(fill="x", padx=6, pady=(0, 6))
        self.loss_label = ttk.Label(info, text="損耗%: --", font=("Segoe UI", 20, "bold"))
        self.loss_label.pack(side="left")
        self.detail_label = ttk.Label(info, text="", justify="left")
        self.detail_label.pack(side="left", padx=20)

        # --- 底部: 執行按鈕 + 狀態列 ---
        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        self.run_button = ttk.Button(bottom, text="執行比對 (Run)", command=self._on_run)
        self.run_button.pack(side="left")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left", padx=12)

    def _file_row(self, parent, label, var, command, row):
        ttk.Label(parent, text=label, width=20).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="瀏覽", command=command).grid(row=row, column=2)

    # ------------------------------------------------------------------
    # 輸入: 檔案選取
    # ------------------------------------------------------------------
    def _on_pick_golden(self):
        path = filedialog.askopenfilename(
            title="選擇標準品影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        self.golden_path.set(path)
        self._load_golden_preview(path)

    def _on_pick_sample(self):
        path = filedialog.askopenfilename(
            title="選擇待測樣品影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if path:
            self.sample_path.set(path)

    def _on_pick_roi_path(self):
        path = filedialog.asksaveasfilename(
            title="ROI 定義檔路徑", defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            self.roi_path.set(path)

    def _on_pick_out_path(self):
        path = filedialog.asksaveasfilename(
            title="輸出圖檔路徑", defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if path:
            self.out_path.set(path)

    def _on_load_roi(self):
        path = self.roi_path.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror("錯誤", f"找不到 ROI 檔案: {path}")
            return
        try:
            roi = RoiDefinition.from_json(path)
        except Exception as e:
            messagebox.showerror("錯誤", f"讀取 ROI 失敗: {e}")
            return
        self._draw_roi_rect_from_original(roi.rect)
        self.status_var.set(f"已載入 ROI: {path} (矩形 {roi.rect})")

    # ------------------------------------------------------------------
    # 標準品畫布: 顯示影像 (含輪廓疊圖) + 滑鼠拖曳選 ROI
    # ------------------------------------------------------------------
    def _load_golden_preview(self, path: str):
        # 注意: 一定要先在「原始解析度」的影像上用 cv2.drawContours 畫輪廓線，
        # 再整張縮小顯示。若反過來先縮小影像、再把 CHAIN_APPROX_NONE 回傳的
        # 逐像素密集點直接用 PIL 連線畫上去，會因為多個原始像素被壓縮到同一個
        # 顯示像素、加上鋸齒走位順序，畫出完全失真的雜訊狀鋸齒線。
        self.golden_canvas.delete("all")
        self.roi_rect_canvas_id = None
        self.roi_rect_original = None

        try:
            result = extract_contour(path, DEFAULT_CONFIG.preprocess)
            thickness = max(2, round(result.image.shape[1] / 500))
            vis_bgr = draw_contour_overlay(result.image, result.contour,
                                            color=(0, 200, 0), thickness=thickness)
            base_img = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
            self.status_var.set("已偵測標準品輪廓 (綠線)，請拖曳滑鼠框選比對區域。")
        except Exception as e:
            self.status_var.set(f"輪廓擷取失敗 ({e})，仍可直接框選 ROI 矩形。")
            try:
                base_img = Image.open(path).convert("RGB")
            except Exception as e2:
                messagebox.showerror("錯誤", f"無法讀取影像: {e2}")
                return

        w, h = base_img.size
        scale = min(GOLDEN_CANVAS_W / w, GOLDEN_CANVAS_H / h)
        disp = base_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        self.golden_scale = scale

        self.golden_photo = ImageTk.PhotoImage(disp)
        self.golden_canvas.create_image(0, 0, anchor="nw", image=self.golden_photo)
        self.golden_canvas.config(width=disp.width, height=disp.height)

    def _on_canvas_press(self, event):
        self._drag_start = (event.x, event.y)
        if self.roi_rect_canvas_id is not None:
            self.golden_canvas.delete(self.roi_rect_canvas_id)
            self.roi_rect_canvas_id = None

    def _on_canvas_drag(self, event):
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        if self.roi_rect_canvas_id is not None:
            self.golden_canvas.delete(self.roi_rect_canvas_id)
        self.roi_rect_canvas_id = self.golden_canvas.create_rectangle(
            x0, y0, event.x, event.y, outline="#ffcc00", width=2,
        )

    def _on_canvas_release(self, event):
        if self._drag_start is None or self.golden_scale <= 0:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None

        cx, cy = min(x0, x1), min(y0, y1)
        cw, ch = abs(x1 - x0), abs(y1 - y0)
        if cw < 4 or ch < 4:
            self.status_var.set("框選範圍太小，請重新拖曳一個矩形。")
            return

        # 轉換回標準品原始影像像素座標
        s = self.golden_scale
        self.roi_rect_original = (cx / s, cy / s, cw / s, ch / s)
        self.status_var.set(f"已框選 ROI (原始像素座標): {tuple(round(v, 1) for v in self.roi_rect_original)}")

    def _draw_roi_rect_from_original(self, rect):
        x, y, w, h = rect
        s = self.golden_scale
        if self.roi_rect_canvas_id is not None:
            self.golden_canvas.delete(self.roi_rect_canvas_id)
        self.roi_rect_canvas_id = self.golden_canvas.create_rectangle(
            x * s, y * s, (x + w) * s, (y + h) * s, outline="#ffcc00", width=2,
        )
        self.roi_rect_original = (x, y, w, h)

    # ------------------------------------------------------------------
    # 輸出: 執行比對 pipeline，並把結果顯示回畫面
    # ------------------------------------------------------------------
    def _on_run(self):
        if self._running:
            return

        golden = self.golden_path.get().strip()
        sample = self.sample_path.get().strip()
        roi_path = self.roi_path.get().strip() or None
        out_path = self.out_path.get().strip() or "output/result.png"
        method = self.method_var.get()

        if not golden or not os.path.exists(golden):
            messagebox.showerror("錯誤", "請先選擇有效的標準品影像。")
            return
        if not sample or not os.path.exists(sample):
            messagebox.showerror("錯誤", "請先選擇有效的待測樣品影像。")
            return

        roi_ready = bool(roi_path and os.path.exists(roi_path)) or self.roi_rect_original is not None
        if not roi_ready:
            messagebox.showerror("錯誤", "請先在標準品畫面上拖曳框選一個 ROI 矩形，或載入既有 ROI 定義檔。")
            return

        self._running = True
        self.run_button.config(state="disabled")
        self.status_var.set("執行中，請稍候 (對齊 + 缺陷偵測 + 損耗計算)...")

        thread = threading.Thread(
            target=self._run_pipeline_worker,
            args=(golden, sample, roi_path, self.roi_rect_original, method, out_path),
            daemon=True,
        )
        thread.start()

    def _run_pipeline_worker(self, golden, sample, roi_path, roi_rect, method, out_path):
        try:
            summary = run_pipeline(
                golden_path=golden, sample_path=sample, roi_path=roi_path,
                roi_rect=roi_rect, method=method, out_path=out_path,
            )
            self.after(0, self._on_run_success, summary)
        except Exception as e:
            self.after(0, self._on_run_error, e)

    def _on_run_success(self, summary: dict):
        self._running = False
        self.run_button.config(state="normal")
        self.status_var.set("比對完成。")

        self.loss_label.config(text=f"損耗%: {summary['loss_percent']:.2f}%")
        self.detail_label.config(text=(
            f"對齊方法: {summary['alignment_method']}  (殘差 {summary['alignment_residual_px']:.2f}px)\n"
            f"缺陷區段數: {summary['n_defect_segments']}\n"
            f"偏差面積: {summary['total_defect_area_px2']:.1f} px^2\n"
            f"ROI 弧長: {summary['roi_arclength_px']:.1f} px"
        ))

        try:
            _, disp, _ = load_fitted(summary["visualization"], RESULT_CANVAS_W, RESULT_CANVAS_H)
            self.result_photo = ImageTk.PhotoImage(disp)
            self.result_canvas.delete("all")
            self.result_canvas.create_image(0, 0, anchor="nw", image=self.result_photo)
        except Exception:
            pass

    def _on_run_error(self, error: Exception):
        self._running = False
        self.run_button.config(state="normal")
        self.status_var.set("執行失敗，請見錯誤訊息。")
        messagebox.showerror("執行失敗", str(error))


if __name__ == "__main__":
    app = BladeInspectorGUI()
    app.mainloop()
