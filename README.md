# 陶瓷刀刃缺角/裂痕影像比對檢測 (原型)

透過「標準品輪廓」與「待測樣品輪廓」的對齊比對，計算使用者指定 ROI 區域內的
損耗百分比，並以**輪廓幾何偏差**（而非像素顏色/亮度）判定缺陷，自動排除表面
汙漬造成的誤判。

## 環境需求

- Python 3.10+ (本機驗證使用 Anaconda Python 3.9 + opencv-python 4.13 / numpy 1.26 / matplotlib 3.8)
- `pip install opencv-python numpy matplotlib`

## 專案結構

核心系統整合為單一檔案 `main.py`，內含前處理、ROI、對齊、缺陷偵測、損耗計算與
視覺化的完整邏輯 (依序以區塊註解 1~8 標示)，一次執行 `run_pipeline()` 就會依序
把對齊、幾何比對、缺陷驗證跑完；測試資料產生與驗收腳本仍拆成獨立檔案，方便單獨
重跑而不動到核心邏輯:

```
main.py                   核心系統 (單檔案):
                            1. Config          全域可調參數
                            2. Contour utils   等弧長重取樣/法向量/最近點/平滑
                            3. 模組1 前處理與輪廓擷取
                            4. 模組2 ROI 選取工具
                            5. 模組3 影像對齊 (ORB+RANSAC / PCA+ICP + 比較)
                            6. 模組4 缺陷偵測 (僅用幾何座標)
                            7. 模組5 損耗% 計算 + 視覺化
                            8. run_pipeline() 整合流程 + CLI 入口
gui.py                    桌面 GUI (Tkinter)，包裝 main.run_pipeline() 提供輸入/輸出操作介面
contour_tool.py           輪廓框線圖工具 (pipeline 第一步): 單張影像即時調參數看輪廓結果
interactive_segment.py   點擊式互動分割核心邏輯 (mean-shift + flood fill + 可選 GrabCut)
segment_click_tool.py    點擊式互動分割工具: 點一下選出要辨識的區域 (背景不均勻時用這個)
run_gui.bat               Windows 一鍵啟動腳本 (雙擊即可開啟比對 GUI)
run_contour_tool.bat      Windows 一鍵啟動腳本 (雙擊即可開啟輪廓框線圖工具)
run_segment_tool.bat      Windows 一鍵啟動腳本 (雙擊即可開啟點擊式分割工具)
synthetic_data.py        合成測試圖產生器 (無真實刀片照片時的驗證資料)
test_pipeline.py          驗收測試腳本 (呼叫 main.run_pipeline，對應專案 4 項驗收標準)
roi_defs/                 ROI 定義 json 輸出目錄
test_data/                 合成測試影像輸出目錄
output/                    視覺化結果輸出目錄
```

## 快速開始 (合成資料驗證)

```bash
python test_pipeline.py
```

此腳本會:
1. 產生合成刀刃測試圖 (`test_data/`)：`golden`(標準品)、`identical`(自身複製)、
   `stained`(輪廓完好+汙漬)、`chipped`(輪廓缺角)，以及各自加上平移/旋轉/縮放
   微擾 (`jittered_*`) 的版本。
2. 依序跑完整 pipeline，並在 `output/` 產生每個案例的疊圖結果 (green=標準品、
   red=樣品、orange=偵測到的缺陷區段)。
3. 檢查 6 項判定 (對應專案的 4 項驗收標準，其中標準4拆成 identical/chipped/stained
   三種微擾情境驗證)，全部通過會印出「全部通過」。

## 輪廓框線圖工具 (pipeline 第一步，先驗證輪廓擷取)

在做 ROI/對齊/比對之前，先用這個工具確認「輪廓擷取」這一步在實際照片上準不準:

```bash
python contour_tool.py
```

Windows 使用者可雙擊 `run_contour_tool.bat` 一鍵啟動。選一張影像後會即時顯示
偵測到的輪廓框線 (綠線)，並提供二值化方法、明暗極性 (`invert_binary`)、模糊/
形態學核大小、最小輪廓面積等參數即時調整，方便針對實際拍攝環境校正。可另存
框線圖結果。

> 實測發現：目前的真實照片背景並非單一均勻底色 (一側是白牆紋理、一側是深色
> 物體)，單純灰階二值化只能正確框出物體對著白牆的邊，物體與深色背景交界處
> 無法乾淨分離——這時請改用下面的「點擊式互動分割工具」。

## 點擊式互動分割工具 (背景不均勻、需要手動點選目標區域時用)

效果類似 SAM「點一下選出區域」，但不需要模型/GPU，用傳統影像處理實作:
先用 mean-shift 濾波把整張影像攤平成大片近似單一顏色的區塊，使用者點擊
目標物體後，從該點做 flood fill 抓出顏色相近且相連的區域，畫出輪廓框線。
特別適合「待測物體顏色與背景/其他物體有明顯色相差異」的情況 (例如米色陶瓷
片 vs 灰階金屬治具/牆面)。

```bash
python segment_click_tool.py
```

Windows 使用者可雙擊 `run_segment_tool.bat` 一鍵啟動。選好影像後，工具會
在背景計算 mean-shift 底圖 (約 3~6 秒，視影像大小)，完成後直接點擊畫面中
要辨識瑕疵的區域即可看到綠色輪廓框線與面積數字。可調整「顏色容忍度」
(選太大/太小時) 或勾選「GrabCut 細修邊界」(較慢但邊界更貼合) 後重新點擊。
核心邏輯在 [interactive_segment.py](interactive_segment.py)，回傳結構與
`main.py` 的 `extract_contour()` 相容，之後可直接接上 ROI/對齊/缺陷偵測流程。

## 桌面 GUI (輸入/輸出操作介面，完整比對流程)

```bash
python gui.py
```

Windows 使用者也可以直接雙擊 `run_gui.bat` 一鍵啟動 (會自動偵測含
opencv-python/numpy/matplotlib/Pillow 的 Python 環境，找不到時會提示安裝
`requirements.txt`)。

不需要額外框架，用標準函式庫 `tkinter` + `Pillow` 顯示影像縮圖:

- **輸入**: 上方「瀏覽」選擇標準品/待測樣品影像；標準品會顯示在左側畫布並疊上偵測到
  的輪廓 (綠線)，直接用滑鼠拖曳框選比對區域 (ROI，黃色矩形)；也可以指定既有的
  ROI json 路徑並按「載入既有 ROI」沿用先前定義。可選擇對齊方法 (auto/orb/icp)
  與輸出圖檔路徑。
- **輸出**: 按「執行比對 (Run)」後，右側會顯示損耗% (大字)、對齊方法與殘差、
  缺陷區段數、偏差面積等數字，以及完整的視覺化疊圖 (標準品綠線 / 樣品紅線 /
  缺陷橘線)。運算在背景執行緒進行，不會卡住視窗。

GUI 只是 `main.run_pipeline()` 的操作介面，核心比對/驗證邏輯完全共用，兩者算出
的損耗% 會一致。

## 對真實照片使用 Demo (CLI)

```bash
python main.py --golden path/to/golden.jpg --sample path/to/sample.jpg \
    --roi roi_defs/blade_roi.json --roi-rect 100,50,80,200 \
    --method auto --out output/result.png
```

- `--roi`: ROI 定義 json 的讀取/儲存路徑。若檔案已存在，直接讀取沿用。
- `--roi-rect x,y,w,h`: 若 `--roi` 指定的檔案不存在，用這個矩形 (影像像素座標)
  在標準品輪廓上建立新的 ROI 並存檔。之後同一片刀的其他樣品都可以重複使用同一個
  ROI 定義檔 (不需要每次都重新框選)。
- 若兩者皆未提供，會嘗試開啟 OpenCV 互動式視窗，用滑鼠拖曳框選 ROI 矩形
  (需要有顯示器的環境)。
- `--method`: `auto` (預設，兩種對齊方法都跑，挑選殘差較小者)、`orb`、`icp`。

執行後會在終端機印出使用的對齊方法、殘差、損耗% 等摘要 JSON，並在 `--out`
路徑輸出視覺化圖片。

## 核心設計原則

- **缺陷判定只看輪廓幾何座標，不看像素顏色/亮度**：`main.py` 的模組4區塊 (`detect_defects`)
  從頭到尾只操作對齊後的輪廓點座標 (`canonical_resample` 重新取樣後的點)，計算樣品邊緣
  相對標準邊緣沿法向量方向的偏移量。表面汙漬只改變顏色/紋理、不改變幾何輪廓，
  因此不會被這個函式看見，自然被排除在缺陷判定之外。
- **ROI 的可攜性**：ROI 儲存為「標準化等弧長參數索引區間」
  (`RoiDefinition.start_idx` / `end_idx`，定義在 `canonical_resample` 產生的
  標準化座標上)，而非原始像素座標或原始輪廓點索引。只要樣品輪廓先經過
  模組3 (`compare_and_align` / `transform_points`) 對齊轉換到標準品座標系，
  就能用同一套 ROI 定義正確映射到任何一張新拍攝的樣品圖。
- **雙對齊方法 + 自動比較**：模組3同時實作 `align_orb_ransac` (依賴影像紋理特徵)
  與 `align_pca_icp` (形心+主軸粗對齊，再用 ICP 細修，純幾何不需要紋理)，由
  `compare_and_align` 兩者都跑並依對齊後殘差 (輪廓最近點平均距離) 挑選較穩定的結果。
  實測發現：合成測試圖是均勻色塊、幾乎沒有紋理特徵，ORB 常因特徵點不足而失敗，
  此時系統會自動退回使用 PCA+ICP；真實刀片照片若表面紋理豐富，ORB 可能會勝出。
- **一次呼叫跑完對齊+驗證+比對**：`run_pipeline()` 是唯一的整合入口，內部依序呼叫
  `extract_contour` → ROI 建立/讀取 → `compare_and_align` → `transform_points` →
  `detect_defects` → `compute_loss_percent` → `visualize_result`，不需要手動分開執行
  多支程式；`main.py` 本身也可以直接當函式庫 `import` 使用 (`from main import run_pipeline`)。

## 損耗% 計算方式

預設 (`EvaluationConfig.method = "area"`):

```
loss% = (ROI 內所有缺陷區段的偏差面積總和) / (ROI 弧長 × reference_depth_px) × 100
```

`reference_depth_px` 是一個可調參數 (代表用來把「ROI 弧長」換算成「基準面積」的
典型刀刃寬度)，目前先給一個合理預設值，之後應該用實際量測到的刀刃資料校正。
另外也實作了 `method = "length"` (缺陷弧長 / ROI 弧長)，可依實測數據比較哪種
定義方式更符合實際損耗判斷需求。

## 關鍵可調參數 (皆在 `main.py` 開頭的 Config 區塊)

| 參數 | 說明 |
|---|---|
| `preprocess.threshold_method` / `invert_binary` | 二值化方法與亮暗物體極性 (物體比背景暗要設 `invert_binary=True`) |
| `preprocess.min_contour_area` | 過濾雜訊用的最小輪廓面積 |
| `resample.n_points` | 輪廓等弧長重新取樣點數 (解析度) |
| `alignment.orb_min_inliers` / `ransac_reproj_threshold` | ORB+RANSAC 對齊的失敗判定門檻 |
| `alignment.icp_max_iterations` / `icp_outlier_reject_distance` | ICP 疊代設定 |
| `defect.min_deviation_px` | 判定為缺陷的最小幾何偏差 (過濾邊緣雜訊) |
| `defect.min_defect_length_points` | 判定為缺陷區段的最小長度 (過濾單點雜訊) |
| `defect.nearest_point_search_window` | 樣品/標準品對應點的搜尋窗口，避免誤配對到輪廓另一側 |
| `evaluation.method` / `reference_depth_px` | 損耗% 計算方式與基準深度 |

## 已知限制 (原型階段)

- ROI 選取工具目前假設同一個 ROI 矩形選到的是輪廓上「一段連續弧」；若矩形同時
  框到輪廓上兩段不相鄰的弧 (少見情況)，目前只會保留其中最長的連續區段。
- ICP 對齊的初始猜測依賴主軸方向 (PCA)，若刀刃形狀接近對稱 (主軸方向不明確)，
  初始猜測可能不穩定；已用「兩個候選旋轉角 (相差180度) 取殘差較小者」處理，
  但極端對稱形狀仍可能需要人工介入。
- 目前所有驗證都基於合成測試圖；換成真實刀片照片後，請先用單一組照片跑過
  `main.py`，檢視 `output/result.png` 疊圖是否合理，再依照上表調整參數。
