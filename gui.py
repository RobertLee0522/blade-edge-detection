"""
陶瓷刀刃缺角/裂痕影像比對檢測 -- 桌面 GUI (SAM2 分割版)。

操作流程:
  1. 選擇標準品影像與待測樣品影像
  2. 在「標準品」分頁左鍵點擊刀片 -> SAM2 分割出輪廓 (綠線)
     在「樣品」分頁左鍵點擊刀片 -> 同樣分割出輪廓
     (兩張圖各自需要點一次，因為手持拍攝時物體位置不一定相同)
  3. 回到「標準品」分頁，勾選「框選 ROI 模式」後拖曳滑鼠框出要比對的區域
  4. 按「執行比對」-> 輸出損耗%、對齊殘差與視覺化疊圖

執行 (必須用 sam2 專屬環境):
    conda activate sam2
    python gui.py
或直接雙擊 run_gui.bat

核心運算邏輯全部沿用 main.py / sam2_segment.py，這裡只是操作介面。
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from main import RoiDefinition, run_pipeline
from sam2_segment import Sam2Segmenter, Sam2Config, load_image_bgr

CANVAS_W, CANVAS_H = 640, 520
RESULT_CANVAS_W, RESULT_CANVAS_H = 900, 450


class _ImageSlot:
    """儲存一張影像 (標準品或樣品) 的狀態。"""

    def __init__(self, label):
        self.label = label
        self.path = None
        self.image_bgr = None
        self.embedding_ready = False
        self.click = None          # (x, y) 原始影像座標
        self.result = None         # SegmentResult
        self.display_scale = 1.0


class BladeInspectorGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("陶瓷刀刃缺角/裂痕影像比對檢測 (SAM2)")
        self.geometry("1620x950")

        self.golden = _ImageSlot("標準品")
        self.sample = _ImageSlot("樣品")

        self.golden_path_var = tk.StringVar()
        self.sample_path_var = tk.StringVar()
        self.roi_path_var = tk.StringVar(value="roi_defs/blade_roi.json")
        self.out_path_var = tk.StringVar(value="output/result.png")
        self.method_var = tk.StringVar(value="auto")
        self.roi_mode = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="請先選擇標準品與樣品影像。")

        self.segmenter = Sam2Segmenter(Sam2Config())
        self.active = self.golden

        self.roi_rect_original = None
        self._drag_start = None
        self._roi_canvas_id = None
        self._busy = False
        self._running = False
        self.photo = None
        self.result_photo = None

        self._build_layout()

    # ------------------------------------------------------------------
    # 版面
    # ------------------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self._file_row(top, "標準品影像:", self.golden_path_var,
                       lambda: self._pick_image(self.golden), 0)
        self._file_row(top, "待測樣品影像:", self.sample_path_var,
                       lambda: self._pick_image(self.sample), 1)

        opt = ttk.Frame(top)
        opt.grid(row=2, column=0, columnspan=3, sticky="we", pady=(6, 0))
        ttk.Label(opt, text="ROI 檔:").pack(side="left")
        ttk.Entry(opt, textvariable=self.roi_path_var, width=28).pack(side="left", padx=4)
        ttk.Button(opt, text="載入既有 ROI", command=self._load_roi).pack(side="left")
        ttk.Label(opt, text="  對齊:").pack(side="left")
        ttk.Combobox(opt, textvariable=self.method_var, values=["auto", "orb", "icp"],
                     width=6, state="readonly").pack(side="left", padx=4)
        ttk.Label(opt, text="  輸出:").pack(side="left")
        ttk.Entry(opt, textvariable=self.out_path_var, width=26).pack(side="left", padx=4)
        top.columnconfigure(1, weight=1)

        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both")

        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="both")
        self.golden_tab = ttk.Frame(self.tabs)
        self.sample_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.golden_tab, text="標準品 (點擊分割 + 框選 ROI)")
        self.tabs.add(self.sample_tab, text="樣品 (點擊分割)")
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_change)

        # 兩個分頁共用同一個 canvas，切換分頁時重畫
        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H,
                                bg="#dddddd", cursor="cross")
        self.canvas.pack(padx=4, pady=6)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)

        ctrl = ttk.Frame(left)
        ctrl.pack(fill="x", padx=4)
        ttk.Checkbutton(ctrl, text="框選 ROI 模式 (拖曳滑鼠框出比對區域)",
                        variable=self.roi_mode).pack(side="left")
        ttk.Button(ctrl, text="清除本張分割", command=self._clear_active).pack(side="right")

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        res_frame = ttk.LabelFrame(right, text="比對結果")
        res_frame.pack(fill="both", expand=True)
        self.result_canvas = tk.Canvas(res_frame, width=RESULT_CANVAS_W,
                                        height=RESULT_CANVAS_H, bg="white")
        self.result_canvas.pack(padx=6, pady=6)

        info = ttk.Frame(res_frame)
        info.pack(fill="x", padx=6, pady=(0, 6))
        self.loss_label = ttk.Label(info, text="損耗%: --", font=("Segoe UI", 22, "bold"))
        self.loss_label.pack(side="left")
        self.detail_label = ttk.Label(info, text="", justify="left")
        self.detail_label.pack(side="left", padx=20)

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        self.run_button = ttk.Button(bottom, text="執行比對 (Run)", command=self._on_run)
        self.run_button.pack(side="left")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left", padx=12)

    def _file_row(self, parent, label, var, command, row):
        ttk.Label(parent, text=label, width=14).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="瀏覽", command=command).grid(row=row, column=2)

    # ------------------------------------------------------------------
    # 影像載入 + SAM2 embedding
    # ------------------------------------------------------------------
    def _pick_image(self, slot: _ImageSlot):
        path = filedialog.askopenfilename(
            title=f"選擇{slot.label}影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        try:
            img = load_image_bgr(path)
        except Exception as e:
            messagebox.showerror("錯誤", f"無法讀取影像: {e}")
            return

        slot.path = path
        slot.image_bgr = img
        slot.embedding_ready = False
        slot.click = None
        slot.result = None
        (self.golden_path_var if slot is self.golden else self.sample_path_var).set(path)

        if slot is self.golden:
            self.roi_rect_original = None

        self.tabs.select(self.golden_tab if slot is self.golden else self.sample_tab)
        self._render()
        self._prepare_embedding(slot)

    def _prepare_embedding(self, slot: _ImageSlot):
        """為指定影像計算 SAM2 embedding (背景執行緒，避免卡住畫面)。"""
        if self._busy:
            messagebox.showinfo("請稍候", "另一張影像正在計算中，請稍候再試。")
            return
        self._busy = True
        first = not self.segmenter.is_loaded
        self.status_var.set(
            f"正在{'載入 SAM2 模型並' if first else ''}計算{slot.label}影像 embedding，請稍候..."
        )
        threading.Thread(target=self._embed_worker, args=(slot,), daemon=True).start()

    def _embed_worker(self, slot: _ImageSlot):
        try:
            self.segmenter.set_image(slot.image_bgr)
            self.after(0, self._on_embed_done, slot, None)
        except Exception as e:
            self.after(0, self._on_embed_done, slot, e)

    def _on_embed_done(self, slot: _ImageSlot, error):
        self._busy = False
        if error is not None:
            self.status_var.set("SAM2 初始化失敗。")
            messagebox.showerror("SAM2 初始化失敗", str(error))
            return
        slot.embedding_ready = True
        self.segmenter._current_slot = slot
        self.status_var.set(
            f"{slot.label}已就緒 (device={self.segmenter.device})，請左鍵點擊刀片進行分割。"
        )

    # ------------------------------------------------------------------
    # 分頁 / 顯示
    # ------------------------------------------------------------------
    def _on_tab_change(self, _event=None):
        self.active = self.golden if self.tabs.index("current") == 0 else self.sample
        self._render()

    def _render(self):
        slot = self.active
        self.canvas.delete("all")
        self._roi_canvas_id = None
        if slot.image_bgr is None:
            self.canvas.config(width=CANVAS_W, height=CANVAS_H)
            return

        vis = slot.image_bgr.copy()
        h, w = vis.shape[:2]
        thickness = max(2, round(w / 400))

        if slot.result is not None:
            cv2.drawContours(vis, [slot.result.contour_raw], -1, (0, 255, 0), thickness)
        if slot.click is not None:
            cv2.circle(vis, slot.click, thickness * 4, (0, 0, 255), -1)

        slot.display_scale = min(CANVAS_W / w, CANVAS_H / h)
        dw, dh = max(1, int(w * slot.display_scale)), max(1, int(h * slot.display_scale))
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS))
        self.canvas.config(width=dw, height=dh)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)

        if slot is self.golden and self.roi_rect_original is not None:
            x, y, rw, rh = self.roi_rect_original
            s = slot.display_scale
            self._roi_canvas_id = self.canvas.create_rectangle(
                x * s, y * s, (x + rw) * s, (y + rh) * s, outline="#ffcc00", width=2)

    # ------------------------------------------------------------------
    # 滑鼠事件
    # ------------------------------------------------------------------
    def _to_image_coords(self, event, slot):
        x = int(event.x / slot.display_scale)
        y = int(event.y / slot.display_scale)
        h, w = slot.image_bgr.shape[:2]
        return max(0, min(w - 1, x)), max(0, min(h - 1, y))

    def _on_press(self, event):
        slot = self.active
        if slot.image_bgr is None:
            return
        if self.roi_mode.get() and slot is self.golden:
            self._drag_start = (event.x, event.y)
            return
        if not self._ready(slot):
            return
        slot.click = self._to_image_coords(event, slot)
        self._segment(slot)

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        if self._roi_canvas_id is not None:
            self.canvas.delete(self._roi_canvas_id)
        x0, y0 = self._drag_start
        self._roi_canvas_id = self.canvas.create_rectangle(
            x0, y0, event.x, event.y, outline="#ffcc00", width=2)

    def _on_release(self, event):
        if self._drag_start is None:
            return
        slot = self.golden
        x0, y0 = self._drag_start
        self._drag_start = None
        cx, cy = min(x0, event.x), min(y0, event.y)
        cw, ch = abs(event.x - x0), abs(event.y - y0)
        if cw < 5 or ch < 5:
            self.status_var.set("框選範圍太小，請重新拖曳。")
            return
        s = slot.display_scale
        self.roi_rect_original = (cx / s, cy / s, cw / s, ch / s)
        self.status_var.set(
            "已框選 ROI: " + str(tuple(round(v, 1) for v in self.roi_rect_original)))

    def _on_right_click(self, event):
        """右鍵 = 負向提示點，用來排除選取範圍中多餘的部分。"""
        slot = self.active
        if slot.image_bgr is None or slot.click is None or not self._ready(slot):
            return
        neg = self._to_image_coords(event, slot)
        self._segment(slot, negative=[neg])

    def _ready(self, slot) -> bool:
        if self._busy or not slot.embedding_ready:
            messagebox.showinfo("請稍候", "SAM2 尚未準備完成，請稍候再點擊。")
            return False
        return True

    def _segment(self, slot: _ImageSlot, negative=None):
        # 兩張影像共用一個 segmenter，切換影像時要重設 embedding
        if getattr(self.segmenter, "_current_slot", None) is not slot:
            self.status_var.set(f"切換到{slot.label}影像，重新計算 embedding...")
            self.update_idletasks()
            try:
                self.segmenter.set_image(slot.image_bgr)
                self.segmenter._current_slot = slot
            except Exception as e:
                messagebox.showerror("錯誤", f"切換影像失敗: {e}")
                return
        try:
            slot.result = self.segmenter.segment_from_click(
                slot.click[0], slot.click[1], negative_points=negative)
        except Exception as e:
            self.status_var.set(f"{slot.label}分割失敗: {e}")
            return
        self._render()
        area = cv2.contourArea(slot.result.contour_raw)
        self.status_var.set(
            f"{slot.label}分割完成: 輪廓點數={len(slot.result.contour)}, "
            f"面積={area:.0f}px^2, score={slot.result.score:.4f}"
        )

    def _clear_active(self):
        slot = self.active
        slot.click = None
        slot.result = None
        if slot is self.golden:
            self.roi_rect_original = None
        self._render()
        self.status_var.set(f"已清除{slot.label}的分割結果。")

    # ------------------------------------------------------------------
    def _load_roi(self):
        path = self.roi_path_var.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror("錯誤", f"找不到 ROI 檔案: {path}")
            return
        try:
            roi = RoiDefinition.from_json(path)
        except Exception as e:
            messagebox.showerror("錯誤", f"讀取 ROI 失敗: {e}")
            return
        self.roi_rect_original = tuple(roi.rect)
        self.tabs.select(self.golden_tab)
        self._render()
        self.status_var.set(f"已載入 ROI: {path}")

    # ------------------------------------------------------------------
    # 執行完整比對
    # ------------------------------------------------------------------
    def _on_run(self):
        if self._running:
            return
        if self.golden.path is None or self.sample.path is None:
            messagebox.showerror("錯誤", "請先選擇標準品與樣品影像。")
            return
        if self.golden.click is None or self.sample.click is None:
            messagebox.showerror(
                "錯誤", "請先在「標準品」與「樣品」兩個分頁各點擊一次刀片完成分割。")
            return

        roi_path = self.roi_path_var.get().strip() or None
        roi_ready = (roi_path and os.path.exists(roi_path)) or self.roi_rect_original is not None
        if not roi_ready:
            messagebox.showerror(
                "錯誤", "請先勾選「框選 ROI 模式」並在標準品上拖曳框出比對區域，或載入既有 ROI。")
            return

        self._running = True
        self.run_button.config(state="disabled")
        self.status_var.set("執行中 (SAM2 分割 + 對齊 + 缺陷偵測)，請稍候...")
        threading.Thread(target=self._run_worker, args=(
            self.golden.path, self.sample.path, roi_path, self.roi_rect_original,
            self.method_var.get(), self.out_path_var.get().strip() or "output/result.png",
            self.golden.click, self.sample.click,
        ), daemon=True).start()

    def _run_worker(self, golden, sample, roi_path, roi_rect, method, out_path, gclick, sclick):
        try:
            summary = run_pipeline(
                golden_path=golden, sample_path=sample, roi_path=roi_path,
                roi_rect=roi_rect, method=method, out_path=out_path,
                segmenter="sam2", golden_click=gclick, sample_click=sclick,
            )
            self.after(0, self._on_run_ok, summary)
        except Exception as e:
            self.after(0, self._on_run_err, e)

    def _on_run_ok(self, summary: dict):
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
            img = Image.open(summary["visualization"]).convert("RGB")
            w, h = img.size
            s = min(RESULT_CANVAS_W / w, RESULT_CANVAS_H / h)
            disp = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
            self.result_photo = ImageTk.PhotoImage(disp)
            self.result_canvas.delete("all")
            self.result_canvas.create_image(0, 0, anchor="nw", image=self.result_photo)
        except Exception:
            pass

        # 對齊殘差過大時提醒使用者，避免把「分割到錯物體」的結果誤當成真實損耗
        if summary["alignment_residual_px"] > 30:
            messagebox.showwarning(
                "對齊殘差偏大",
                f"對齊殘差 {summary['alignment_residual_px']:.1f}px 偏大，"
                "損耗% 可能不可信。\n常見原因: 兩張圖分割到的不是同一個物體，"
                "或拍攝角度差異過大。\n請確認兩張圖的綠色輪廓都正確框住刀片。"
            )

    def _on_run_err(self, error: Exception):
        self._running = False
        self.run_button.config(state="normal")
        self.status_var.set("執行失敗。")
        messagebox.showerror("執行失敗", str(error))


if __name__ == "__main__":
    app = BladeInspectorGUI()
    app.mainloop()
