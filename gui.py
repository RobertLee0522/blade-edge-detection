"""
陶瓷刀刃缺角/裂痕影像比對檢測 -- 整合式桌面 GUI (SAM2 分割)。

一個視窗跑完整條流程，不需要開其他程式:
  步驟1 選擇標準品與待測樣品影像
  步驟2 在「標準品」分頁左鍵點擊刀片 -> SAM2 分割出輪廓
  步驟3 樣品分割 (二選一):
          a) 按「⚡ 自動找出樣品物體」-> 程式自動比對出同一個物體 (免點擊)
          b) 在「樣品」分頁左鍵點擊刀片 -> 手動分割
        直接按執行比對也會自動處理這一步。
  步驟4 回標準品分頁，框選要比對的 ROI 區域
  步驟5 執行比對 -> 損耗% + 對齊殘差 + 視覺化疊圖

分割微調 (兩個分頁都可用):
  左鍵 = 選取物體 / 右鍵 = 排除多餘區域 (可連續點多個)
  「切換候選 mask」= 在 SAM2 給的多個候選之間切換

執行 (需要 sam2 環境):
    conda activate sam2
    python gui.py
或直接雙擊 run_gui.bat

核心運算邏輯全部沿用 main.py / sam2_segment.py，這裡只是操作介面。
"""

from __future__ import annotations

import math
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

import inspection
import segment_cache
from main import (RoiDefinition, run_pipeline, auto_find_matching_object, DEFAULT_CONFIG,
                   imwrite_unicode, create_roi_from_rect)
from sam2_segment import Sam2Segmenter, Sam2Config, load_image_bgr

CANVAS_W, CANVAS_H = 660, 540
RESULT_CANVAS_W, RESULT_CANVAS_H = 880, 440

DONE, TODO = "✔", "○"

# 結果檢視: (按鈕文字, summary/files 的 key)
VIEW_CHOICES = [
    ("裂紋框選", "edge_defects"),
    ("疊圖", "visualization"),
    ("相減", "diff"),
    ("偏差熱圖", "heatmap"),
    ("刃口展開", "edge_scan"),
]

VIEW_HINTS = {
    "edge_defects": "刃口裂紋框在原始照片上，右側是全解析度特寫 (裂紋在縮圖上看不見)",
    "visualization": "缺陷圈在原始照片上",
    "diff": "白=兩者都有料　紅=缺料　藍=多料　灰=容差內忽略",
    "heatmap": "缺料深度色階，不套門檻。洋紅=ROI，標籤含被排除的原因",
    "edge_scan": "沿 ROI 展開的刃口帶，抓輪廓沒變的裂痕/崩損",
}


class _ImageSlot:
    """一張影像 (標準品或樣品) 的完整狀態。"""

    def __init__(self, label):
        self.label = label
        self.path = None
        self.image_bgr = None
        self.embedding_ready = False
        self.click = None              # 正向提示點 (x, y)
        self.negative_points = []      # 負向提示點 [(x, y), ...]
        self.result = None             # SegmentResult
        self.candidate_index = 0
        self.display_scale = 1.0

    @property
    def segmented(self) -> bool:
        return self.result is not None

    def reset_segmentation(self):
        self.click = None
        self.negative_points = []
        self.result = None
        self.candidate_index = 0


class BladeInspectorGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("陶瓷刀刃缺角/裂痕影像比對檢測 (SAM2 整合版)")
        self.geometry("1660x980")

        self.golden = _ImageSlot("標準品")
        self.sample = _ImageSlot("樣品")

        self.golden_path_var = tk.StringVar()
        self.sample_path_var = tk.StringVar()
        self.roi_path_var = tk.StringVar(value="golden_profiles/default/roi.json")
        self.profile_var = tk.StringVar(value="default")   # 目前使用的標準品檔
        self.out_path_var = tk.StringVar(value="output/result.png")
        self.method_var = tk.StringVar(value="auto")
        self.segmenter_var = tk.StringVar(value="sam2")
        self.roi_mode = tk.BooleanVar(value=False)
        # 邊框資訊快取: 同一張圖分割過就存起來，下次開同一張圖直接讀回來
        self.use_cache_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="步驟1: 請先選擇標準品與待測樣品影像。")
        self.steps_var = tk.StringVar()

        self.segmenter = Sam2Segmenter(Sam2Config())
        self.active = self.golden

        self.roi_rect_original = None
        self._drag_start = None
        self._roi_canvas_id = None
        self._busy = False
        self._pending_embed = None     # 等前一張算完要接著算的影像 (見 _prepare_embedding)
        self._running = False
        self.photo = None
        self.result_photo = None
        self.last_summary = None
        self.view_var = tk.StringVar(value="visualization")
        self.result_views = {}         # view key -> 圖檔路徑
        # 結果圖的縮放/平移狀態。刃口展開圖又長又扁，縮到畫布寬度後細節
        # 全糊掉，一定要能放大看，所以這裡保留原圖再自己做視窗變換。
        self.result_src = None         # 原始 PIL Image (全解析度)
        self.view_fit_scale = 1.0      # 整張剛好塞滿畫布的倍率
        self.view_scale = 1.0          # 目前倍率 (畫布 px / 原圖 px)
        self.view_origin = [0.0, 0.0]  # 畫布左上角對應的原圖座標
        self._pan_from = None

        self._build_layout()
        self._refresh_steps()
        # 使用者常常只想丟缺陷圖進來，不想每次都重選+重點標準品——
        # 若 golden_profiles/default 已經建檔過，開程式就直接把它當標準品用。
        self._autoload_golden_profile()

    # ------------------------------------------------------------------
    # 版面
    # ------------------------------------------------------------------
    def _build_layout(self):
        # --- 步驟指示列 ---
        steps = ttk.Frame(self, padding=(10, 8, 10, 0))
        steps.pack(fill="x")
        ttk.Label(steps, textvariable=self.steps_var,
                  font=("Segoe UI", 10, "bold"), foreground="#0a5").pack(side="left")

        # --- 標準品檔管理 ---
        # 一片刀有正反兩面，多個料號就會有多組標準品 (例如 2 個料號 x 正反
        # = 4 組)。每一組各自記住自己的遮罩/輪廓/ROI，這裡負責切換與建檔。
        gp = ttk.LabelFrame(self, text="標準品檔 (正反面 / 不同料號各建一組)", padding=8)
        gp.pack(fill="x", padx=10, pady=(6, 0))
        ttk.Label(gp, text="目前使用:").pack(side="left")
        self.profile_combo = ttk.Combobox(gp, textvariable=self.profile_var, width=22,
                                           state="readonly")
        self.profile_combo.pack(side="left", padx=4)
        self.profile_combo.bind("<<ComboboxSelected>>", lambda e: self._load_profile())
        ttk.Button(gp, text="載入", width=6,
                   command=self._load_profile).pack(side="left", padx=2)
        ttk.Button(gp, text="⚡ 自動挑選", width=11,
                   command=self._auto_pick_profile).pack(side="left", padx=2)
        ttk.Button(gp, text="另存為標準品...", width=15,
                   command=self._save_profile).pack(side="left", padx=2)
        ttk.Button(gp, text="刪除", width=6,
                   command=self._delete_profile).pack(side="left", padx=2)
        self.profile_info = ttk.Label(gp, text="", foreground="#666")
        self.profile_info.pack(side="left", padx=(10, 0))

        # --- 檔案選擇 ---
        top = ttk.LabelFrame(self, text="步驟1: 選擇影像", padding=8)
        top.pack(fill="x", padx=10, pady=(6, 0))
        self._file_row(top, "標準品影像:", self.golden_path_var,
                       lambda: self._pick_image(self.golden), 0)
        self._file_row(top, "待測樣品影像:", self.sample_path_var,
                       lambda: self._pick_image(self.sample), 1)
        top.columnconfigure(1, weight=1)

        body = ttk.Frame(self, padding=(10, 8))
        body.pack(fill="both", expand=True)

        # --- 左: 影像分頁 + 分割控制 ---
        left = ttk.Frame(body)
        left.pack(side="left", fill="both")

        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="x")
        self.golden_tab = ttk.Frame(self.tabs)
        self.sample_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.golden_tab, text="  步驟2: 標準品 (點擊分割 + 框選 ROI)  ")
        self.tabs.add(self.sample_tab, text="  步驟3: 樣品 (點擊分割，或用自動比對)  ")
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H,
                                bg="#dddddd", cursor="cross")
        self.canvas.pack(padx=2, pady=6)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)

        ttk.Label(left, foreground="#555", justify="left",
                  text="左鍵=選取物體    右鍵=排除多餘區域 (可連續點)    "
                       "選錯物體時按「切換候選 mask」").pack(anchor="w", padx=2)

        ctrl = ttk.Frame(left)
        ctrl.pack(fill="x", padx=2, pady=(6, 0))
        ttk.Button(ctrl, text="切換候選 mask", command=self._cycle_candidate).pack(side="left")
        ttk.Button(ctrl, text="清除本張分割", command=self._clear_active).pack(side="left", padx=4)
        ttk.Button(ctrl, text="另存本張輪廓/遮罩", command=self._save_active).pack(side="left")

        auto_row = ttk.Frame(left)
        auto_row.pack(fill="x", padx=2, pady=(6, 0))
        self.auto_button = ttk.Button(
            auto_row, text="⚡ 自動找出樣品物體 (免點擊步驟3)",
            command=self._auto_match_sample)
        self.auto_button.pack(side="left")
        ttk.Label(auto_row, foreground="#555",
                  text="  ← 點完標準品後按這個，程式自動在樣品圖找同一個物體").pack(side="left")

        roi_row = ttk.Frame(left)
        roi_row.pack(fill="x", padx=2, pady=(8, 0))
        ttk.Checkbutton(roi_row, text="步驟4: 框選 ROI 模式 (在標準品上拖曳出比對區域)",
                        variable=self.roi_mode).pack(side="left")

        self.seg_info = ttk.Label(left, text="", justify="left", foreground="#333")
        self.seg_info.pack(anchor="w", padx=2, pady=(6, 0))

        # --- 右: 結果 ---
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))

        res = ttk.LabelFrame(right, text="步驟5: 比對結果", padding=6)
        res.pack(fill="both", expand=True)

        # 檢視切換: 同一次比對會產生好幾張圖，各自回答不同問題 ——
        # 判 OK 但肉眼有瑕疵時，要看的是「熱圖」跟「刃口展開」而不是疊圖。
        view_row = ttk.Frame(res)
        view_row.pack(fill="x", padx=4, pady=(0, 4))
        ttk.Label(view_row, text="檢視:").pack(side="left")
        for label, key in VIEW_CHOICES:
            ttk.Radiobutton(view_row, text=label, value=key, variable=self.view_var,
                            command=self._on_view_change).pack(side="left", padx=2)
        self.zoom_label = ttk.Label(view_row, text="100%", width=6, foreground="#333")
        self.zoom_label.pack(side="left", padx=(10, 0))
        ttk.Button(view_row, text="重設", width=5,
                   command=lambda: self._fit_view(render=True)).pack(side="left")
        self.view_hint = ttk.Label(view_row, text="", foreground="#666")
        self.view_hint.pack(side="left", padx=(10, 0))

        self.result_canvas = tk.Canvas(res, width=RESULT_CANVAS_W,
                                        height=RESULT_CANVAS_H, bg="white",
                                        cursor="fleur")
        self.result_canvas.pack(padx=4, pady=4)
        # 滾輪縮放 (以游標為中心) / 拖曳平移 / 雙擊還原
        self.result_canvas.bind("<MouseWheel>", self._on_result_wheel)
        self.result_canvas.bind("<Button-4>", self._on_result_wheel)   # Linux 滾輪上
        self.result_canvas.bind("<Button-5>", self._on_result_wheel)   # Linux 滾輪下
        self.result_canvas.bind("<ButtonPress-1>", self._on_result_pan_start)
        self.result_canvas.bind("<B1-Motion>", self._on_result_pan_move)
        self.result_canvas.bind("<Double-Button-1>", lambda e: self._fit_view(render=True))

        info = ttk.Frame(res)
        info.pack(fill="x", padx=4, pady=(4, 0))
        self.loss_label = ttk.Label(info, text="損耗%: --", font=("Segoe UI", 24, "bold"))
        self.loss_label.pack(side="left")
        self.detail_label = ttk.Label(info, text="", justify="left")
        self.detail_label.pack(side="left", padx=20)

        opt = ttk.LabelFrame(right, text="選項", padding=6)
        opt.pack(fill="x", pady=(8, 0))
        ttk.Label(opt, text="ROI 檔:").pack(side="left")
        ttk.Entry(opt, textvariable=self.roi_path_var, width=26).pack(side="left", padx=4)
        ttk.Button(opt, text="瀏覽...", command=self._browse_roi).pack(side="left")
        ttk.Button(opt, text="載入既有 ROI", command=self._load_roi).pack(side="left")
        ttk.Label(opt, text="  對齊:").pack(side="left")
        ttk.Combobox(opt, textvariable=self.method_var, values=["auto", "orb", "icp"],
                     width=6, state="readonly").pack(side="left", padx=4)
        ttk.Label(opt, text="  輸出:").pack(side="left")
        ttk.Entry(opt, textvariable=self.out_path_var, width=24).pack(side="left", padx=4)
        ttk.Checkbutton(opt, text="沿用已存的邊框", variable=self.use_cache_var).pack(
            side="left", padx=(10, 0))
        ttk.Button(opt, text="清除邊框快取", command=self._clear_cache).pack(side="left", padx=4)
        ttk.Label(opt, text="  分割:").pack(side="left")
        self.seg_combo = ttk.Combobox(
            opt, textvariable=self.segmenter_var,
            values=["sam2", "sam2_ultralytics", "color", "threshold"],
            width=14, state="readonly"
        )
        self.seg_combo.pack(side="left", padx=4)
        self.seg_combo.bind("<<ComboboxSelected>>", self._on_segmenter_changed)

        # --- 底部 ---
        bottom = ttk.Frame(self, padding=(10, 6, 10, 10))
        bottom.pack(fill="x")
        self.run_button = ttk.Button(bottom, text="執行比對 (Run)", command=self._on_run)
        self.run_button.pack(side="left")
        ttk.Label(bottom, textvariable=self.status_var, foreground="#333").pack(side="left", padx=12)

    def _file_row(self, parent, label, var, command, row):
        ttk.Label(parent, text=label, width=14).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="瀏覽", command=command).grid(row=row, column=2)

    def _refresh_steps(self):
        """更新頂端的步驟完成狀態，讓使用者一眼看出下一步該做什麼。"""
        roi_ok = self.roi_rect_original is not None
        marks = [
            f"{DONE if self.golden.path and self.sample.path else TODO} 1.選影像",
            f"{DONE if self.golden.segmented else TODO} 2.標準品分割",
            f"{DONE if self.sample.segmented else TODO} 3.樣品分割(可自動)",
            f"{DONE if roi_ok else TODO} 4.框選ROI",
            f"{DONE if self.last_summary else TODO} 5.執行比對",
        ]
        self.steps_var.set("     ".join(marks))

    # ------------------------------------------------------------------
    # 影像載入 + SAM2 embedding
    # ------------------------------------------------------------------
    def _refresh_profile_list(self, select: str = None):
        """重新抓一次已建檔的標準品清單。"""
        names = inspection.list_goldens()
        self.profile_combo["values"] = names
        if select and select in names:
            self.profile_var.set(select)
        elif self.profile_var.get() not in names:
            self.profile_var.set(names[0] if names else "")
        self._refresh_profile_info()
        return names

    def _refresh_profile_info(self):
        name = self.profile_var.get()
        if not name:
            self.profile_info.config(text="尚未建立任何標準品檔", foreground="#c00")
            return
        try:
            roi = inspection.load_roi_for_golden(name)
        except Exception:
            roi = None
        self.profile_info.config(
            text=(f"已設定偵測範圍 (輪廓 {roi.start_idx}-{roi.end_idx})" if roi
                  else "⚠ 這組還沒框選 ROI —— 不框的話刃口掃描不會執行"),
            foreground="#666" if roi else "#c60")

    def _apply_profile(self, profile, name: str, note: str = "") -> None:
        """把載入的標準品檔套進畫面狀態。"""
        self.golden.path = profile.source_image
        self.golden.image_bgr = profile.result.image
        self.golden.result = profile.result
        self.golden.click = None
        self.golden.negative_points = []
        self.golden.candidate_index = 0
        self.golden.embedding_ready = False
        self.golden_path_var.set(profile.source_image)
        # ROI 跟著這一組標準品走 —— 正反面的刃口位置不同，共用一個 roi.json
        # 會把另一面的範圍套到這一面上
        self.roi_path_var.set(f"golden_profiles/{name}/roi.json")
        self.roi_rect_original = tuple(profile.roi.rect) if profile.roi is not None else None
        self.profile_var.set(name)
        self._refresh_profile_info()
        self._render()
        self._refresh_steps()
        self.status_var.set(note or f"已載入標準品檔 '{name}'，可直接選擇待測樣品影像。")

    def _load_profile(self, name: str = None) -> bool:
        """切換到指定的標準品檔 (影像/遮罩/輪廓/ROI 全部換成那一組的)。"""
        name = name or self.profile_var.get()
        if not name:
            return False
        try:
            profile = inspection.load_golden(name)
        except Exception as e:
            messagebox.showerror("錯誤", f"載入標準品檔 '{name}' 失敗:\n{e}")
            return False
        self._apply_profile(profile, name)
        return True

    def _auto_pick_profile(self):
        """
        拿目前的樣品去比對每一組標準品檔，自動切換到最像的那一組。

        分得出正反面是因為比對時關掉了鏡射 —— 正反面外形互為鏡像，
        開著鏡射兩面都會完美對上 (實測都是 4.39px)，關掉之後對錯面
        會跳到 36px 等級 (詳見 inspection.align_to_golden)。
        """
        if self.sample.result is None:
            messagebox.showinfo(
                "需要先取得樣品輪廓",
                "自動挑選要拿樣品的形狀去比對每一組標準品。\n\n"
                "請先在「樣品」分頁點擊刀片，或按「⚡ 自動找出樣品物體」。")
            return
        names = inspection.list_goldens()
        if len(names) < 2:
            messagebox.showinfo("不需要挑選",
                                f"目前只有 {len(names)} 組標準品檔，沒有可挑的對象。")
            return

        self.status_var.set(f"正在比對 {len(names)} 組標準品檔...")
        self.update_idletasks()
        try:
            best, ranking = inspection.pick_best_golden(self.sample.result, names=names)
        except Exception as e:
            messagebox.showerror("錯誤", f"自動挑選失敗:\n{e}")
            return
        if best is None:
            messagebox.showwarning("沒有對得上的",
                                    "所有標準品檔都對不上這個樣品。\n"
                                    "可能是樣品分割抓錯東西，或這個料號還沒建檔。")
            return

        detail = "  ".join(f"{n}={p:.1f}px" for n, p, e in ranking[:4] if e is None)
        self._load_profile(best)
        # 第一名與第二名差太少代表兩組長得太像，挑錯的風險高，要講出來
        finite = [r for r in ranking if r[2] is None]
        if len(finite) >= 2 and finite[1][1] < finite[0][1] * 2.0:
            messagebox.showwarning(
                "挑選結果可能不可靠",
                f"最像的是 '{best}' ({finite[0][1]:.1f}px)，但第二名 "
                f"'{finite[1][0]}' ({finite[1][1]:.1f}px) 很接近。\n\n"
                f"兩組標準品的外形太相似，自動挑選分不出來，請手動確認。")
        self.status_var.set(f"自動挑選 -> '{best}'   (對位誤差: {detail})")

    def _save_profile(self):
        """
        把目前畫面上的標準品 (含已框選的 ROI) 存成一組標準品檔。

        用 save_golden_from_result 而不是 register_golden: 存的是使用者
        在畫面上確認過的那個分割結果，重跑 SAM2 會得到不一樣的輪廓。
        """
        if self.golden.result is None:
            messagebox.showwarning("尚未分割",
                                    "請先在「標準品」分頁點擊刀片完成分割，再存成標準品檔。")
            return
        from tkinter import simpledialog
        name = simpledialog.askstring(
            "另存為標準品",
            "取一個好認的名字，例如:\n"
            "  partA_front / partA_back / partB_front / partB_back\n\n"
            "名稱:", parent=self)
        if not name:
            return
        name = name.strip().replace(os.sep, "_").replace("/", "_")
        if not name:
            return
        if name in inspection.list_goldens() and not messagebox.askyesno(
                "覆蓋確認", f"標準品檔 '{name}' 已存在，要覆蓋嗎?\n"
                            f"(它已框選的 ROI 會保留)"):
            return
        try:
            inspection.save_golden_from_result(
                self.golden.result, self.golden.path or "", name,
                segmenter=self.segmenter_var.get(), scale=None,
                roi_rect=self.roi_rect_original)
            # ROI 是跟著標準品檔走的，一起存進這一組底下
            if self.roi_rect_original is not None:
                h, w = self.golden.result.mask.shape[:2]
                roi = create_roi_from_rect(self.golden.result.contour,
                                            self.roi_rect_original, (w, h),
                                            DEFAULT_CONFIG.resample)
                inspection.save_roi_for_golden(name, roi)
        except Exception as e:
            messagebox.showerror("錯誤", f"建檔失敗:\n{e}")
            return
        self._refresh_profile_list(select=name)
        self.roi_path_var.set(f"golden_profiles/{name}/roi.json")
        self.status_var.set(f"已存成標準品檔 '{name}'。")

    def _delete_profile(self):
        name = self.profile_var.get()
        if not name:
            return
        if not messagebox.askyesno("刪除確認",
                                    f"確定要刪除標準品檔 '{name}' 嗎?\n"
                                    f"它的遮罩、輪廓與 ROI 都會一併刪掉，無法復原。"):
            return
        try:
            inspection.delete_golden(name)
        except Exception as e:
            messagebox.showerror("錯誤", f"刪除失敗:\n{e}")
            return
        names = self._refresh_profile_list()
        self.status_var.set(f"已刪除標準品檔 '{name}'。"
                            + (f" 目前使用 '{names[0]}'。" if names else ""))

    def _autoload_golden_profile(self, name: str = None) -> bool:
        """
        開程式時把已建檔的標準品直接讀回來 (影像/遮罩/輪廓都是建檔時存好的)。
        使用者只想丟缺陷圖進來看結果，不該每次都要重選+重點標準品。

        找不到檔案或讀取失敗都靜默跳過 (維持原本手動選標準品的流程)，
        不彈錯誤視窗——這只是「有的話就順手用」，不是必要條件。
        """
        names = self._refresh_profile_list()
        if self.golden.result is not None:
            return True
        name = name or (self.profile_var.get() if self.profile_var.get() in names
                        else (names[0] if names else None))
        if not name:
            print("[GoldenProfile] 目前沒有任何標準品檔可自動載入")
            return False
        try:
            profile = inspection.load_golden(name)
        except Exception as e:
            print(f"[GoldenProfile] 沒有可自動載入的標準品檔 '{name}': {e}")
            return False
        self._apply_profile(profile, name,
                            note=f"已自動載入標準品檔 '{name}'，可直接選擇待測樣品影像。")
        return True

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

        if slot is self.sample:
            self._autoload_golden_profile()

        slot.path = path
        slot.image_bgr = img
        slot.embedding_ready = False
        slot.reset_segmentation()
        (self.golden_path_var if slot is self.golden else self.sample_path_var).set(path)

        if slot is self.golden:
            self.roi_rect_original = None

        self.tabs.select(self.golden_tab if slot is self.golden else self.sample_tab)

        # 同一張圖上次已經分割過就直接把邊框讀回來，不必再點一次、也不必再算一次。
        if self._restore_from_cache(slot):
            self._render()
            self._refresh_steps()
            # 樣品讀回快取邊框也算「已分割」——不該因為之前算過就跳過自動辨識，
            # 否則使用者重新載入同一張缺陷圖時什麼都不會發生，看起來像沒反應。
            # 這個判斷要在 _prepare_embedding() 之前做：那個函式一呼叫就會把
            # self._busy 同步設成 True (背景執行緒才剛起步)，如果放在它後面，
            # 下面的 not self._busy 永遠是 False，自動執行比對就再也不會被觸發。
            auto_ran = False
            if (slot is self.sample and self.golden.segmented
                    and not self._busy and not self._running):
                auto_ran = True
                self._maybe_auto_run()
            if not auto_ran and self.segmenter_var.get() in ("sam2", "sam2_ultralytics"):
                self._prepare_embedding(slot)   # 仍先備好 embedding，方便使用者改點
            return

        self._render()
        self._refresh_steps()

        # 樣品(缺陷圖)只要標準品已分割好，就不必手動點擊，直接背景自動比對。
        if (slot is self.sample and self.golden.segmented
                and self.segmenter_var.get() in ("sam2", "sam2_ultralytics")
                and not self._busy and not self._running):
            self._auto_match_sample()
            return

        self._prepare_embedding(slot)

    def _maybe_auto_run(self):
        """樣品邊框已經有了 (無論是剛自動比對出來，還是從快取讀回來)，
        ROI 也備妥的話就直接接著跑完整比對，不必再等使用者按「執行比對」。"""
        roi_path = self.roi_path_var.get().strip() or None
        roi_ready = self.roi_rect_original is not None or (roi_path and os.path.exists(roi_path))
        if roi_ready:
            self._on_run()
        else:
            self.status_var.set(
                self.status_var.get() + "  → 接著回標準品分頁框選 ROI 或載入既有 ROI 檔。")

    # ------------------------------------------------------------------
    # 分割結果快取 (邊框資訊存檔，同一張圖不用重複檢測)
    # ------------------------------------------------------------------
    def _cache_key(self, slot: _ImageSlot):
        return segment_cache.make_key(slot.path, self.segmenter_var.get(), "gui")

    def _restore_from_cache(self, slot: _ImageSlot) -> bool:
        if not self.use_cache_var.get() or not slot.path:
            return False
        hit = segment_cache.load(self._cache_key(slot), slot.path)
        if hit is None:
            return False
        slot.result = hit
        slot.candidate_index = 0
        self._update_seg_info()
        self.status_var.set(
            f"{slot.label}: 已讀回上次存下來的邊框 (輪廓點數={len(hit.contour)})，"
            "不需要重新分割。要重新分割就直接點擊影像，或按「清除分割」。"
        )
        return True

    def _store_to_cache(self, slot: _ImageSlot):
        if not self.use_cache_var.get() or slot.result is None or not slot.path:
            return
        segment_cache.save(self._cache_key(slot), slot.result, slot.path,
                           self.segmenter_var.get(), note=slot.label)

    def _prepare_embedding(self, slot: _ImageSlot):
        seg_mode = self.segmenter_var.get()
        if seg_mode in ("color", "threshold"):
            self.status_var.set(f"正在以 {seg_mode} 分割{slot.label}影像...")
            self.update_idletasks()
            try:
                if seg_mode == "color":
                    from color_segment import segment_ceramic
                    slot.result = segment_ceramic(slot.path, scale=1.0)
                else: # threshold
                    from main import extract_contour
                    slot.result = extract_contour(slot.path)
                self._store_to_cache(slot)
                self.status_var.set(f"{slot.label}分割完成 ({seg_mode})。")
                self._render()
                self._update_seg_info()
                self._refresh_steps()
            except Exception as e:
                self.status_var.set(f"{slot.label}分割失敗: {e}")
                messagebox.showerror("分割失敗", str(e))
            return

        if self._busy:
            # 排隊，不要丟掉 —— 直接 return 的話這張圖的 embedding 永遠不會算，
            # embedding_ready 卡在 False，之後點擊只會一直跳「SAM2 尚未準備完成」。
            # 典型情境: 選完標準品 (模型還在載入) 馬上接著選樣品。
            self._pending_embed = slot
            self.status_var.set(
                f"{slot.label}影像已排入佇列，等前一張算完就會自動接著算...")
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
            self._pending_embed = None
            self.status_var.set("SAM2 初始化失敗。")
            messagebox.showerror("SAM2 初始化失敗", str(error))
            return
        slot.embedding_ready = True
        self.segmenter._current_slot = slot
        step = "步驟2" if slot is self.golden else "步驟3"
        self.status_var.set(
            f"{step}: {slot.label}已就緒 (device={self.segmenter.device})，請左鍵點擊刀片。"
        )

        # 接著算排隊中的那一張 (通常是樣品)
        pending, self._pending_embed = self._pending_embed, None
        if pending is not None and pending is not slot and pending.image_bgr is not None:
            self._prepare_embedding(pending)

    # ------------------------------------------------------------------
    # 分頁 / 顯示
    # ------------------------------------------------------------------
    def _on_tab_change(self, _event=None):
        self.active = self.golden if self.tabs.index("current") == 0 else self.sample
        self._render()
        self._update_seg_info()

    def _render(self):
        slot = self.active
        self.canvas.delete("all")
        self._roi_canvas_id = None
        if slot.image_bgr is None:
            self.canvas.config(width=CANVAS_W, height=CANVAS_H)
            return

        vis = slot.image_bgr.copy()
        h, w = vis.shape[:2]
        t = max(2, round(w / 400))

        if slot.result is not None:
            cv2.drawContours(vis, [slot.result.contour_raw], -1, (0, 255, 0), t)
        if slot.click is not None:
            cv2.circle(vis, slot.click, t * 4, (0, 0, 255), -1)
        for p in slot.negative_points:
            r = t * 4
            cv2.line(vis, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), (255, 0, 255), t)
            cv2.line(vis, (p[0] - r, p[1] + r), (p[0] + r, p[1] - r), (255, 0, 255), t)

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

    def _update_seg_info(self):
        slot = self.active
        if slot.result is None:
            self.seg_info.config(text=f"{slot.label}: 尚未分割")
            return
        area = cv2.contourArea(slot.result.contour_raw)
        all_masks = getattr(slot.result, "all_masks", [])
        score = getattr(slot.result, "score", 0.0)
        n_cand = len(all_masks) or 1
        self.seg_info.config(
            text=(f"{slot.label}: 輪廓點數={len(slot.result.contour)}  面積={area:.0f}px²  "
                  f"score={score:.4f}  "
                  f"候選={slot.candidate_index + 1}/{n_cand}  "
                  f"負向點={len(slot.negative_points)}")
        )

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
        if self.segmenter_var.get() in ("color", "threshold"):
            return
        if not self._ready(slot):
            return
        slot.click = self._to_image_coords(event, slot)
        slot.negative_points = []
        slot.candidate_index = 0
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
        self._refresh_steps()
        self.status_var.set(
            "步驟4完成，ROI = " + str(tuple(round(v, 1) for v in self.roi_rect_original)) +
            "，可按「執行比對」。")

    def _on_right_click(self, event):
        """右鍵 = 累加負向提示點，排除選取範圍中多餘的部分。"""
        slot = self.active
        if slot.image_bgr is None:
            return
        if self.segmenter_var.get() in ("color", "threshold"):
            return
        if slot.click is None:
            messagebox.showinfo("提示", "請先用左鍵點選要分割的刀片，再用右鍵排除多餘區域。")
            return
        if not self._ready(slot):
            return
        slot.negative_points.append(self._to_image_coords(event, slot))
        slot.candidate_index = 0
        self._segment(slot)

    def _ready(self, slot) -> bool:
        """
        點擊前檢查這張圖的 SAM2 embedding 好了沒。

        沒好的話不是直接擋掉就算了 —— 而是當場把它排/算出來。
        以前只回 False 的版本會卡死: 只要 embedding 因為任何原因沒算成
        (例如選圖時另一張正在計算)，這張圖就永遠停在「尚未準備完成」，
        使用者怎麼點都沒反應，也沒有任何辦法補救。
        """
        if slot.embedding_ready and not self._busy:
            return True

        if slot.image_bgr is None:
            messagebox.showinfo("請先選影像", f"請先選擇{slot.label}影像。")
            return False

        if self._busy:
            self._pending_embed = slot
            messagebox.showinfo(
                "請稍候", f"另一張影像正在計算中，{slot.label}已排入佇列，"
                          "算完會自動接著算，稍候再點擊即可。")
            return False

        # 沒在忙卻還沒好 -> 補算，讓使用者不必重新選圖也能救回來
        self.status_var.set(f"{slot.label}的 embedding 尚未計算，正在補算...")
        self._prepare_embedding(slot)
        messagebox.showinfo("請稍候", f"正在計算{slot.label}影像的 SAM2 embedding，"
                                      "完成後狀態列會提示，屆時再點擊。")
        return False

    # ------------------------------------------------------------------
    # 分割
    # ------------------------------------------------------------------
    def _ensure_embedding(self, slot) -> bool:
        """兩張影像共用一個 predictor，切換影像時要重算 embedding。"""
        if getattr(self.segmenter, "_current_slot", None) is slot:
            return True
        self.status_var.set(f"切換到{slot.label}影像，重新計算 embedding...")
        self.update_idletasks()
        try:
            self.segmenter.set_image(slot.image_bgr)
            self.segmenter._current_slot = slot
            return True
        except Exception as e:
            messagebox.showerror("錯誤", f"切換影像失敗: {e}")
            return False

    def _segment(self, slot: _ImageSlot):
        if not self._ensure_embedding(slot):
            return
        try:
            slot.result = self.segmenter.segment_from_click(
                slot.click[0], slot.click[1], negative_points=slot.negative_points)
        except Exception as e:
            self.status_var.set(f"{slot.label}分割失敗: {e}")
            return
        self._store_to_cache(slot)
        self._render()
        self._update_seg_info()
        self._refresh_steps()

        nxt = ""
        if not self.sample.segmented:
            nxt = "  → 接著切到「步驟3: 樣品」分頁點擊刀片。"
        elif self.roi_rect_original is None:
            nxt = "  → 接著回標準品分頁，勾選「框選 ROI 模式」拖曳出比對區域。"
        self.status_var.set(f"{slot.label}分割完成 (score={slot.result.score:.4f})。{nxt}")

    def _cycle_candidate(self):
        """在 SAM2 給出的多個候選 mask 之間切換 (選到錯物體時用)。"""
        slot = self.active
        if slot.result is None:
            return
        all_masks = getattr(slot.result, "all_masks", [])
        if not all_masks:
            messagebox.showinfo("提示", "目前沒有候選 mask，請先左鍵點擊分割。")
            return
        if not self._ensure_embedding(slot):
            return

        cands = all_masks
        slot.candidate_index = (slot.candidate_index + 1) % len(cands)
        mask, score = cands[slot.candidate_index]
        try:
            new_result = self.segmenter.result_from_mask(mask, score)
        except Exception as e:
            self.status_var.set(f"切換候選 mask 失敗: {e}")
            return
        new_result.all_masks = cands
        slot.result = new_result
        self._store_to_cache(slot)
        self._render()
        self._update_seg_info()
        self.status_var.set(
            f"{slot.label}已切換到候選 mask {slot.candidate_index + 1}/{len(cands)}。")

    def _auto_match_sample(self):
        """只點標準品，讓程式自動在樣品影像中找出同一個物體。"""
        if self._busy or self._running:
            return
        seg_mode = self.segmenter_var.get()
        if seg_mode in ("color", "threshold"):
            messagebox.showinfo("提示", f"在 {seg_mode} 分割模式下，標準品與樣品皆為全自動分割，無需使用自動比對。")
            return
        if not self.golden.segmented:
            messagebox.showerror("錯誤", "請先完成步驟2: 在「標準品」分頁左鍵點擊刀片。")
            self.tabs.select(self.golden_tab)
            return
        if self.sample.image_bgr is None:
            messagebox.showerror("錯誤", "請先在步驟1選擇待測樣品影像。")
            return

        self._busy = True
        self.auto_button.config(state="disabled")
        self.tabs.select(self.sample_tab)
        self.status_var.set("自動比對中 (在樣品影像上搜尋候選物體)，約需 10 秒...")
        threading.Thread(target=self._auto_match_worker, daemon=True).start()

    def _auto_match_worker(self):
        try:
            # 注意: 這裡在背景執行緒，不能碰任何 tkinter 物件 (不能用 _ensure_embedding)，
            # 只做純運算，UI 更新一律透過 self.after 丟回主執行緒。
            if getattr(self.segmenter, "_current_slot", None) is not self.sample:
                self.segmenter.set_image(self.sample.image_bgr)
                self.segmenter._current_slot = self.sample
            result, residual, n_cand = auto_find_matching_object(
                self.segmenter, self.golden.result, DEFAULT_CONFIG.auto_match,
                progress=lambda m: self.after(0, self.status_var.set, f"自動比對: {m}"),
            )
            self.after(0, self._on_auto_match_done, result, residual, n_cand, None)
        except Exception as e:
            self.after(0, self._on_auto_match_done, None, 0, 0, e)

    def _on_auto_match_done(self, result, residual, n_cand, error):
        self._busy = False
        self.auto_button.config(state="normal")
        if error is not None:
            self.status_var.set("自動比對失敗。")
            messagebox.showerror(
                "自動比對失敗",
                f"{error}\n\n可以改成手動在「樣品」分頁左鍵點擊刀片。")
            return

        self.sample.result = result
        # 記錄形心當作點擊點，讓後續 run_pipeline 能用同一個結果
        M = cv2.moments(result.contour_raw)
        if M["m00"] > 0:
            self.sample.click = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
        self.sample.negative_points = []
        self.sample.candidate_index = 0

        self._store_to_cache(self.sample)
        self._render()
        self._update_seg_info()
        self._refresh_steps()

        self.status_var.set(
            f"自動比對成功: 從 {n_cand} 個候選中選出，對齊殘差 {residual:.2f}px。")
        self._maybe_auto_run()

    def _clear_cache(self):
        n = segment_cache.clear()
        self.status_var.set(f"已清除 {n} 個邊框快取檔。下次開圖會重新分割。")

    def _clear_active(self):
        slot = self.active
        slot.reset_segmentation()
        if slot is self.golden:
            self.roi_rect_original = None
        self._render()
        self._update_seg_info()
        self._refresh_steps()
        self.status_var.set(f"已清除{slot.label}的分割結果。")

    def _save_active(self):
        slot = self.active
        if slot.result is None:
            messagebox.showerror("錯誤", "目前沒有可儲存的分割結果。")
            return
        path = filedialog.asksaveasfilename(
            title=f"另存{slot.label}輪廓框線圖", defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile=f"{'golden' if slot is self.golden else 'sample'}_overlay.png",
        )
        if not path:
            return
        vis = slot.result.image.copy()
        cv2.drawContours(vis, [slot.result.contour_raw], -1, (0, 255, 0),
                          max(2, round(vis.shape[1] / 500)))
        mask_path = os.path.splitext(path)[0] + "_mask.png"
        try:
            # cv2.imwrite 在路徑含中文時會靜默失敗 (回傳 False 但不丟例外)，
            # 存檔對話框選到中文資料夾/檔名是很常見的操作，一定要用 unicode 安全版本。
            imwrite_unicode(path, vis)
            imwrite_unicode(mask_path, slot.result.mask)
        except Exception as e:
            messagebox.showerror("儲存失敗", f"寫入檔案失敗: {e}")
            return
        self.status_var.set(f"已儲存: {path} 與 {mask_path}")

    def _on_segmenter_changed(self, event=None):
        seg_mode = self.segmenter_var.get()
        if seg_mode == "sam2":
            from sam2_segment import Sam2Segmenter, Sam2Config
            self.segmenter = Sam2Segmenter(Sam2Config())
        elif seg_mode == "sam2_ultralytics":
            from sam2_ultralytics import Sam2UltralyticsSegmenter
            self.segmenter = Sam2UltralyticsSegmenter()
        else:
            self.segmenter = None

        # Reset embeddings & status
        self.golden.embedding_ready = False
        self.sample.embedding_ready = False
        
        # Clear active segmentation results to avoid stale masks
        self.golden.reset_segmentation()
        self.sample.reset_segmentation()
        self.roi_rect_original = None

        if self.golden.image_bgr is not None:
            self._prepare_embedding(self.golden)
        if self.sample.image_bgr is not None:
            self._prepare_embedding(self.sample)

        self._render()
        self._refresh_steps()

    # ------------------------------------------------------------------
    def _browse_roi(self):
        initial = os.path.dirname(self.roi_path_var.get().strip()) or "roi_defs"
        if not os.path.isdir(initial):
            initial = "."
        path = filedialog.askopenfilename(
            title="選擇 ROI 檔",
            initialdir=initial,
            filetypes=[("ROI JSON", "*.json"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        self.roi_path_var.set(path)
        self._load_roi()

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
        self._refresh_steps()
        self.status_var.set(f"已載入 ROI: {path}")

    # ------------------------------------------------------------------
    # 執行完整比對
    # ------------------------------------------------------------------
    def _on_run(self):
        if self._running:
            return
        if self.golden.path is None or self.sample.path is None:
            messagebox.showerror("錯誤", "步驟1未完成: 請先選擇標準品與樣品影像。")
            return
        if not self.golden.segmented:
            messagebox.showerror("錯誤", "步驟2未完成: 請在「標準品」分頁左鍵點擊刀片完成分割。")
            self.tabs.select(self.golden_tab)
            return
        # 步驟3 可以不做: 樣品沒分割時，run_pipeline 會自動比對出對應物體
        auto_sample = not self.sample.segmented

        roi_path = self.roi_path_var.get().strip() or None
        if self.roi_rect_original is None and not (roi_path and os.path.exists(roi_path)):
            messagebox.showerror(
                "錯誤", "步驟4未完成: 請勾選「框選 ROI 模式」並在標準品上拖曳出比對區域，"
                        "或載入既有 ROI 檔。")
            self.tabs.select(self.golden_tab)
            return

        self._running = True
        self.run_button.config(state="disabled")
        seg_mode = self.segmenter_var.get()
        self.status_var.set(
            f"執行中 ({seg_mode} 分割 + 對齊 + 缺陷偵測)，請稍候..."
        )
        # 直接把畫面上已確認的分割結果傳進去，不要只傳座標讓 pipeline 重算 ——
        # SAM2 的 mask 無法只靠座標重現，重算會得到不同輪廓，
        # 導致使用者看到的綠線與實際比對用的輪廓不一致。
        threading.Thread(target=self._run_worker, args=(
            self.golden.path, self.sample.path, roi_path, self.roi_rect_original,
            self.method_var.get(), self.out_path_var.get().strip() or "output/result.png",
            self.golden.click, self.golden.result,
            None if auto_sample else self.sample.result,
            seg_mode,
        ), daemon=True).start()

    def _run_worker(self, golden, sample, roi_path, roi_rect, method, out_path,
                     gclick, gresult, sresult, segmenter):
        try:
            # SAM2 分割需在全解析度執行才準確，但對齊比對需要在工作解析度
            # (~750~1000px) 執行，否則 ICP/ORB 的絕對像素門檻會完全失效
            # (p90 從 2px 惡化到 135px)。
            # 若 golden 來自 profile (例如 756×1008)，而 sample 在全解析度
            # (例如 3024×4032)，先把 sample 縮到 golden 的工作解析度，
            # 再送進 run_pipeline 做對齊偵測 —— ROI 座標系跟著 golden 走，
            # 縮的是 sample，完全不影響 ROI。
            if gresult is not None and sresult is not None:
                g_dim = max(gresult.mask.shape[:2])
                s_dim = max(sresult.mask.shape[:2])
                if s_dim > g_dim * 1.5:
                    pre_scale = g_dim / s_dim
                    sresult = inspection.downscale_result(sresult, pre_scale, sample)

            captured = {}
            summary = run_pipeline(
                golden_path=golden, sample_path=sample, roi_path=roi_path,
                roi_rect=roi_rect, method=method, out_path=out_path,
                segmenter=segmenter, golden_click=gclick,
                golden_result=gresult, sample_result=sresult,
                use_cache=self.use_cache_var.get(),
                results_out=captured,
            )

            # 另外把完整結果 (overlay/diff/遮罩/每個缺陷特寫/文字報告) 存到
            # output/results/<樣品檔名>/ —— captured 裡是這次實際用掉的分割結果，
            # 就算步驟3是自動比對出來的也一樣，保證存檔內容與畫面上看到的一致。
            # 若 sample 是 run_pipeline 自動比對找到的 (sresult 原本為 None)，
            # 它可能仍在全解析度；重新用同樣的邏輯確認尺寸，確保比對解析度一致。
            try:
                g_dim = max(captured["golden"].mask.shape[:2])
                s_dim = max(captured["sample"].mask.shape[:2])
                if s_dim > g_dim * 1.5:
                    gscale = g_dim / s_dim
                    g_small = captured["golden"]
                    s_small = inspection.downscale_result(captured["sample"], gscale, sample)
                else:
                    gscale = inspection.auto_geometry_scale(captured["golden"])
                    g_small = inspection.downscale_result(captured["golden"], gscale, golden)
                    s_small = inspection.downscale_result(captured["sample"], gscale, sample)
                report = inspection.inspect_from_results(
                    g_small, golden, s_small, sample,
                    golden_name="gui_session", segmenter=segmenter, scale=gscale,
                    method=method, roi=captured.get("roi"))
                inspection.save_results(report)
                summary["report_dir"] = report.out_dir
                summary["verdict"] = report.verdict
                if report.edge_scan is not None:
                    summary["edge_n_anomalies"] = report.edge_scan.n_anomalies
                # 讓「檢視」切換用得到這幾張圖。熱圖與刃口展開是 save_results
                # 產的，路徑只有 report.files 知道。
                summary["result_files"] = dict(report.files)
            except Exception as e:
                # 這一步失敗不該讓整次比對白費 —— 畫面上的結果照樣顯示，
                # 只是少了存檔的完整報告，印出來讓人知道就好。
                print(f"[Report] 完整結果存檔失敗 (不影響本次顯示結果): {e}")

            self.after(0, self._on_run_ok, summary)
        except Exception as e:
            self.after(0, self._on_run_err, e)

    def _placeholder(self, text: str, color: str):
        self.result_src = None
        self.result_photo = None
        self.result_canvas.delete("all")
        self.result_canvas.create_text(RESULT_CANVAS_W // 2, RESULT_CANVAS_H // 2,
                                        anchor="center", fill=color, text=text)
        self.zoom_label.config(text="--")

    def _on_view_change(self):
        """切換結果檢視。載入原圖後回到「整張剛好塞滿」的狀態。"""
        key = self.view_var.get()
        path = self.result_views.get(key)
        self.view_hint.config(text=VIEW_HINTS.get(key, ""))

        if not path:
            self._placeholder("這張圖這次沒有產生\n(標準品沒設 ROI 時不會有刃口展開圖)",
                               "#999")
            return
        try:
            self.result_src = Image.open(path).convert("RGB")
        except Exception as e:
            self._placeholder(f"讀取失敗\n{e}", "#c00")
            return
        self._fit_view(render=True)

    def _fit_view(self, render: bool = False):
        """回到整張圖剛好塞進畫布的狀態 (縮放 100% 的定義)。"""
        if self.result_src is None:
            return
        w, h = self.result_src.size
        self.view_fit_scale = min(RESULT_CANVAS_W / w, RESULT_CANVAS_H / h)
        self.view_scale = self.view_fit_scale
        self.view_origin = [0.0, 0.0]
        if render:
            self._render_view()

    def _render_view(self):
        """
        依目前的縮放/平移把結果圖畫到畫布上。

        只從原圖裁出「看得到的那一塊」再放大，不是把整張圖放大後裁切 ——
        否則放大 10 倍時會先做出一張上億像素的中間影像。
        """
        img = self.result_src
        if img is None:
            return
        w, h = img.size
        s = self.view_scale

        # 畫布對應到原圖上的可視範圍
        vw, vh = RESULT_CANVAS_W / s, RESULT_CANVAS_H / s
        ox, oy = self.view_origin
        # 圖比視窗小的方向置中，比視窗大的方向夾住不讓它被拖到空白處
        ox = (w - vw) / 2.0 if vw >= w else min(max(ox, 0.0), w - vw)
        oy = (h - vh) / 2.0 if vh >= h else min(max(oy, 0.0), h - vh)
        self.view_origin = [ox, oy]

        box = (math.floor(ox), math.floor(oy),
               math.ceil(ox + vw), math.ceil(oy + vh))
        crop = img.crop(box)                      # 超出邊界的部分 PIL 會補黑
        dw = max(1, int(round((box[2] - box[0]) * s)))
        dh = max(1, int(round((box[3] - box[1]) * s)))
        # 放大時用 NEAREST 才看得到真正的像素 (熱圖要判讀單一像素的顏色)，
        # 縮小時用 LANCZOS 保住細線不斷掉
        resample = Image.NEAREST if s > 1.5 else Image.LANCZOS
        crop = crop.resize((dw, dh), resample)

        frame = Image.new("RGB", (RESULT_CANVAS_W, RESULT_CANVAS_H), "white")
        frame.paste(crop, (int(round((box[0] - ox) * s)), int(round((box[1] - oy) * s))))

        self.result_photo = ImageTk.PhotoImage(frame)
        self.result_canvas.delete("all")
        self.result_canvas.create_image(0, 0, anchor="nw", image=self.result_photo)
        self.zoom_label.config(text=f"{100.0 * s / max(self.view_fit_scale, 1e-9):.0f}%")

    def _on_result_wheel(self, event):
        """滾輪縮放，以游標所指的那一點為中心 (該點在畫面上不動)。"""
        if self.result_src is None:
            return
        up = getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4
        old = self.view_scale
        # 下限 = 整張塞滿 (不讓人縮到比視窗還小)，上限 = 20 倍
        new = min(max(old * (1.25 if up else 1 / 1.25), self.view_fit_scale),
                  self.view_fit_scale * 20.0)
        if abs(new - old) < 1e-9:
            return
        # 游標下的原圖座標，縮放前後要相同
        sx = self.view_origin[0] + event.x / old
        sy = self.view_origin[1] + event.y / old
        self.view_scale = new
        self.view_origin = [sx - event.x / new, sy - event.y / new]
        self._render_view()

    def _on_result_pan_start(self, event):
        self._pan_from = (event.x, event.y, list(self.view_origin))

    def _on_result_pan_move(self, event):
        if self.result_src is None or self._pan_from is None:
            return
        x0, y0, origin0 = self._pan_from
        s = self.view_scale
        self.view_origin = [origin0[0] - (event.x - x0) / s,
                            origin0[1] - (event.y - y0) / s]
        self._render_view()

    def _on_run_ok(self, summary: dict):
        self._running = False
        self.run_button.config(state="normal")
        self.last_summary = summary
        self._refresh_steps()
        if summary.get("report_dir"):
            self.status_var.set(f"比對完成，完整結果 (含文字報告) 已存到 {summary['report_dir']}")
        else:
            self.status_var.set(f"比對完成，結果已存到 {summary['visualization']} "
                                "(完整報告存檔失敗，見終端機訊息)")

        # 主要數字改看遮罩相減的結果 (兩個對齊好的形狀直接相減，
        # 內部裂痕與 ROI 外的缺陷都算得到)，沿輪廓掃描的結果併列參考。
        headline = summary.get("diff_area_loss_percent", summary["loss_percent"])
        verdict = summary.get("verdict", "")
        self.loss_label.config(
            text=f"{verdict}  損耗%: {headline:.2f}%",
            foreground={"NG": "#c00", "OK": "#080"}.get(verdict, "#e07000"))

        lines = [f"對齊方法: {summary['alignment_method']}  "
                 f"(殘差 {summary['alignment_residual_px']:.2f}px)"]
        if summary.get("diff_trusted") is False:
            lines.insert(0, "⚠ 兩個形狀沒有對上，下面的數值不可信 "
                            f"(對位誤差 {summary.get('robust_residual_px', 0):.1f}px > "
                            f"上限 {summary.get('diff_trust_limit_px', 0):.1f}px)")
        if "diff_n_regions" in summary:
            lines += [
                f"遮罩相減: {summary['diff_n_regions']} 個缺陷區塊 "
                f"(缺角 {summary['diff_n_chips']} / 裂痕或孔洞 {summary['diff_n_cracks']})",
                f"缺料面積: {summary['diff_missing_area_px2']:.0f} px²  "
                f"最粗 {summary['diff_max_width_px']:.1f} px  "
                f"容差 {summary['diff_tolerance_px']:.1f} px",
            ]
        lines += [
            f"沿輪廓掃描: {summary['n_defect_segments']} 段, "
            f"損耗 {summary['loss_percent']:.2f}%, "
            f"最深 {summary['max_defect_depth_px']:.1f} px",
        ]
        self.detail_label.config(text="\n".join(lines))

        # 收集這次比對產出的各種檢視。疊圖一定有 (run_pipeline 直接產)，
        # 其餘來自 save_results；存檔失敗時就只剩疊圖，對應的按鈕會停用。
        files = summary.get("result_files", {}) or {}
        self.result_views = {"visualization": summary.get("visualization")}
        for key in ("diff", "heatmap", "edge_scan", "edge_defects"):
            if files.get(key) and os.path.exists(files[key]):
                self.result_views[key] = files[key]
        # 有抓到刃口裂紋就預設顯示它 —— 那是這次比對最該先看到的東西
        if "edge_defects" in self.result_views:
            self.view_var.set("edge_defects")
        elif self.view_var.get() not in self.result_views:
            self.view_var.set("visualization")
        self._on_view_change()

        # 殘差過大代表兩張輪廓沒真的對上，此時損耗% 不可信，主動提醒。
        # 看的是 robust 版本 —— 平均殘差會被缺陷本身拉高，用它會對正常的
        # 「有大缺陷但對得很準」誤報。
        res = summary.get("robust_residual_px", summary["alignment_residual_px"])
        if res > 30:
            messagebox.showwarning(
                "對齊殘差偏大",
                f"對齊殘差 {res:.1f}px 偏大，"
                f"損耗% ({summary['loss_percent']:.2f}%) 可能不可信。\n\n"
                "常見原因: 兩張圖分割到的不是同一個物體，或拍攝角度差異過大。\n"
                "請確認兩個分頁的綠色輪廓都正確框住刀片 "
                "(可用「切換候選 mask」或右鍵排除修正)。"
            )

    def _on_run_err(self, error: Exception):
        self._running = False
        self.run_button.config(state="normal")
        self.status_var.set("執行失敗。")
        messagebox.showerror("執行失敗", str(error))


if __name__ == "__main__":
    app = BladeInspectorGUI()
    app.mainloop()
