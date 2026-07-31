"""
SAM2 點擊式分割工具。

流程:
  1. 選一張影像 -> 背景載入 SAM2 模型並計算影像 embedding (第一次約 3 秒)
  2. 左鍵點擊要分割的物體 (例如米色陶瓷刀片) -> 約 0.2 秒得到輪廓
  3. 若選取範圍不對:
       - 右鍵點擊不想要的區域 (加入負向提示點) 再重新分割
       - 或按「切換候選 mask」在 SAM2 給的多個候選之間切換
  4. 滿意後另存輪廓框線圖 / 遮罩

執行 (必須用 sam2 專屬環境):
    conda activate sam2
    python sam2_tool.py
或直接雙擊 run_sam2_tool.bat

核心分割邏輯在 sam2_segment.py，這裡只是操作介面。
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from sam2_segment import Sam2Segmenter, Sam2Config, load_image_bgr

CANVAS_W, CANVAS_H = 900, 700


class Sam2Tool(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SAM2 點擊式分割工具 -- 左鍵選取 / 右鍵排除")
        self.geometry("1300x850")

        self.image_path = tk.StringVar()
        self.status_var = tk.StringVar(value="請先選擇一張影像。")
        self.mask_selection = tk.StringVar(value="best_score")
        self.min_area = tk.IntVar(value=1000)

        self.segmenter = Sam2Segmenter(Sam2Config())
        self.image_bgr = None
        self.display_scale = 1.0
        self.embedding_ready = False
        self._busy = False

        self.positive_point = None      # (x, y) 原始影像座標
        self.negative_points = []       # [(x, y), ...]
        self.last_result = None
        self.candidate_index = 0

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

        panel = ttk.LabelFrame(body, text="操作與參數")
        panel.pack(side="left", fill="y", padx=(0, 8))

        help_text = (
            "【操作方式】\n"
            "左鍵點擊 = 選取該物體\n"
            "右鍵點擊 = 排除該區域\n"
            "         (加入負向提示點\n"
            "          後自動重新分割)\n\n"
            "選取範圍太大時，在多餘\n"
            "的部分按右鍵即可修正。"
        )
        ttk.Label(panel, text=help_text, justify="left").pack(anchor="w", padx=8, pady=(8, 4))

        ttk.Separator(panel, orient="horizontal").pack(fill="x", padx=8, pady=6)

        ttk.Button(panel, text="切換候選 mask", command=self._cycle_candidate).pack(
            anchor="w", padx=8, pady=2, fill="x")
        ttk.Button(panel, text="清除提示點重來", command=self._clear_points).pack(
            anchor="w", padx=8, pady=2, fill="x")

        ttk.Separator(panel, orient="horizontal").pack(fill="x", padx=8, pady=6)

        ttk.Label(panel, text="預設挑選候選 mask 的方式:").pack(anchor="w", padx=8, pady=(4, 0))
        for label, value in (("模型分數最高", "best_score"), ("面積最大", "largest")):
            ttk.Radiobutton(panel, text=label, value=value,
                            variable=self.mask_selection,
                            command=self._on_selection_mode_change).pack(anchor="w", padx=16)

        ttk.Label(panel, text="最小面積 (px^2):").pack(anchor="w", padx=8, pady=(8, 0))
        ttk.Spinbox(panel, from_=0, to=10000000, increment=500,
                    textvariable=self.min_area, width=12).pack(anchor="w", padx=8)

        self.info_label = ttk.Label(panel, text="", justify="left", wraplength=230)
        self.info_label.pack(anchor="w", padx=8, pady=12)

        right = ttk.LabelFrame(body, text="左鍵點擊要分割的物體 (右鍵排除多餘區域)")
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(right, width=CANVAS_W, height=CANVAS_H,
                                bg="#dddddd", cursor="cross")
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill="x")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left")

    # ------------------------------------------------------------------
    # 影像載入 + embedding
    # ------------------------------------------------------------------
    def _on_pick_image(self):
        path = filedialog.askopenfilename(
            title="選擇影像",
            filetypes=[("影像檔", "*.jpg *.jpeg *.png *.bmp"), ("所有檔案", "*.*")],
        )
        if not path:
            return

        try:
            img = load_image_bgr(path)
        except Exception as e:
            messagebox.showerror("錯誤", f"無法讀取影像: {e}")
            return

        self.image_path.set(path)
        self.image_bgr = img
        self.embedding_ready = False
        self.last_result = None
        self._clear_points(redraw=False)
        self._show_image(img)

        self._busy = True
        first_load = not self.segmenter.is_loaded
        self.status_var.set(
            "正在載入 SAM2 模型並計算影像 embedding，請稍候..." if first_load
            else "正在計算影像 embedding，請稍候..."
        )
        threading.Thread(target=self._embed_worker, daemon=True).start()

    def _embed_worker(self):
        try:
            self.segmenter.set_image(self.image_bgr)
            self.after(0, self._on_embed_done, None)
        except Exception as e:
            self.after(0, self._on_embed_done, e)

    def _on_embed_done(self, error):
        self._busy = False
        if error is not None:
            self.status_var.set("SAM2 初始化失敗。")
            messagebox.showerror("SAM2 初始化失敗", str(error))
            return
        self.embedding_ready = True
        self.status_var.set(
            f"就緒 (device={self.segmenter.device})。請左鍵點擊要分割的物體。"
        )

    # ------------------------------------------------------------------
    # 顯示
    # ------------------------------------------------------------------
    def _show_image(self, bgr_image):
        """在原始解析度影像上畫好標記後再整張縮小顯示，避免縮圖鋸齒失真。"""
        h, w = bgr_image.shape[:2]
        self.display_scale = min(CANVAS_W / w, CANVAS_H / h)
        disp_w = max(1, int(w * self.display_scale))
        disp_h = max(1, int(h * self.display_scale))
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((disp_w, disp_h), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(width=disp_w, height=disp_h)

    def _render(self):
        """畫出目前的分割輪廓與所有提示點。"""
        if self.image_bgr is None:
            return
        vis = self.image_bgr.copy()
        h, w = vis.shape[:2]
        thickness = max(2, round(w / 500))

        if self.last_result is not None:
            cv2.drawContours(vis, [self.last_result.contour_raw], -1, (0, 255, 0), thickness)

        if self.positive_point is not None:
            cv2.circle(vis, self.positive_point, thickness * 4, (0, 0, 255), -1)
        for p in self.negative_points:
            r = thickness * 4
            cv2.line(vis, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), (255, 0, 255), thickness)
            cv2.line(vis, (p[0] - r, p[1] + r), (p[0] + r, p[1] - r), (255, 0, 255), thickness)

        self._show_image(vis)

    # ------------------------------------------------------------------
    # 點擊處理
    # ------------------------------------------------------------------
    def _canvas_to_image(self, event):
        x = int(event.x / self.display_scale)
        y = int(event.y / self.display_scale)
        h, w = self.image_bgr.shape[:2]
        return max(0, min(w - 1, x)), max(0, min(h - 1, y))

    def _ready_check(self) -> bool:
        if self.image_bgr is None:
            messagebox.showerror("錯誤", "請先選擇影像。")
            return False
        if self._busy or not self.embedding_ready:
            messagebox.showinfo("請稍候", "SAM2 尚未準備完成，請稍候再點擊。")
            return False
        return True

    def _on_left_click(self, event):
        if not self._ready_check():
            return
        self.positive_point = self._canvas_to_image(event)
        self.negative_points = []
        self.candidate_index = 0
        self._run_segment()

    def _on_right_click(self, event):
        if not self._ready_check():
            return
        if self.positive_point is None:
            messagebox.showinfo("提示", "請先用左鍵點選要分割的物體，再用右鍵排除多餘區域。")
            return
        self.negative_points.append(self._canvas_to_image(event))
        self.candidate_index = 0
        self._run_segment()

    def _run_segment(self):
        self.segmenter.cfg.mask_selection = self.mask_selection.get()
        self.segmenter.cfg.min_area_px2 = float(self.min_area.get())
        px, py = self.positive_point
        try:
            result = self.segmenter.segment_from_click(
                px, py, negative_points=self.negative_points)
        except Exception as e:
            self.status_var.set(f"分割失敗: {e}")
            self.info_label.config(text="請換一個位置點擊，或調整最小面積門檻。")
            return

        self.last_result = result
        self._render()
        self._update_info()
        neg = f"，負向點 {len(self.negative_points)} 個" if self.negative_points else ""
        self.status_var.set(f"已在 ({px},{py}) 完成分割{neg}。")

    def _cycle_candidate(self):
        """在 SAM2 給出的多個候選 mask 之間切換。"""
        if self.last_result is None or not self.last_result.all_masks:
            messagebox.showinfo("提示", "目前沒有其他候選 mask，請先左鍵點擊分割。")
            return

        candidates = self.last_result.all_masks
        self.candidate_index = (self.candidate_index + 1) % len(candidates)
        mask, score = candidates[self.candidate_index]
        try:
            new_result = self.segmenter.result_from_mask(mask, score)
        except Exception as e:
            self.status_var.set(f"切換候選 mask 失敗: {e}")
            return

        new_result.all_masks = candidates
        self.last_result = new_result
        self._render()
        self._update_info()
        self.status_var.set(
            f"已切換到候選 mask {self.candidate_index + 1}/{len(candidates)}。")

    def _clear_points(self, redraw: bool = True):
        self.positive_point = None
        self.negative_points = []
        self.last_result = None
        self.candidate_index = 0
        self.info_label.config(text="")
        if redraw and self.image_bgr is not None:
            self._show_image(self.image_bgr)
            self.status_var.set("已清除提示點，請重新左鍵點擊。")

    def _on_selection_mode_change(self):
        if self.positive_point is not None and self.embedding_ready:
            self.candidate_index = 0
            self._run_segment()

    def _update_info(self):
        r = self.last_result
        if r is None:
            return
        area = cv2.contourArea(r.contour_raw)
        n_cand = len(r.all_masks) if r.all_masks else 1
        self.info_label.config(
            text=(f"輪廓點數: {len(r.contour)}\n"
                  f"面積: {area:.0f} px^2\n"
                  f"模型分數: {r.score:.4f}\n"
                  f"候選 mask: {self.candidate_index + 1}/{n_cand}")
        )

    # ------------------------------------------------------------------
    def _on_save(self):
        if self.last_result is None:
            messagebox.showerror("錯誤", "目前沒有可儲存的分割結果，請先點擊選出物體。")
            return
        path = filedialog.asksaveasfilename(
            title="另存輪廓框線圖", defaultextension=".png",
            filetypes=[("PNG", "*.png")], initialfile="sam2_overlay.png",
        )
        if not path:
            return

        vis = self.last_result.image.copy()
        thickness = max(2, round(vis.shape[1] / 500))
        cv2.drawContours(vis, [self.last_result.contour_raw], -1, (0, 255, 0), thickness)
        cv2.imwrite(path, vis)

        mask_path = os.path.splitext(path)[0] + "_mask.png"
        cv2.imwrite(mask_path, self.last_result.mask)

        self.status_var.set(f"已儲存: {path} 與 {mask_path}")


if __name__ == "__main__":
    app = Sam2Tool()
    app.mainloop()
