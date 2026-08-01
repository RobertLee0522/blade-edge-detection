# 陶瓷刀刃缺角/裂痕影像比對檢測 (原型)

透過「標準品輪廓」與「待測樣品輪廓」的對齊比對，計算使用者指定 ROI 區域內的
損耗百分比，並以**輪廓幾何偏差**（而非像素顏色/亮度）判定缺陷，自動排除表面
汙漬造成的誤判。

**分割改用 SAM2**：真實照片的背景不均勻（一側白牆、一側金屬治具），傳統閾值/
mean-shift 分割無法把陶瓷片與治具乾淨分開；改用 SAM2 點擊式分割後可精準只框出
待測刀片。

## 環境需求

分割功能需要 **SAM2 專屬環境**（與一般 opencv 專案不同）：

| 項目 | 版本 (本機實測) |
|---|---|
| conda 環境 | `sam2` |
| Python | 3.10.19 |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| GPU | NVIDIA RTX 3080 (CUDA) |
| sam2 套件 | 由 `segment-anything-2` repo 以 `pip install -e .` 安裝 |
| 模型權重 | `sam2.1_hiera_large.pt` (約 898MB) |

執行前請先 `conda activate sam2`，或直接雙擊 `.bat` 啟動腳本（會自動偵測環境）。

**模型權重不納入版控**（`.gitignore` 已排除 `*.pt`）。程式會依序搜尋：
1. 環境變數 `SAM2_CHECKPOINT`
2. 專案下的 `checkpoints/`
3. `Desktop\segment-anything-2\checkpoints`

CPU 也能跑（會自動 fallback），但速度會慢很多。

## 專案結構

```
main.py                   核心系統 (單檔案):
                            1. Config          全域可調參數
                            2. Contour utils   等弧長重取樣/法向量/最近點/平滑
                            3. 模組1 灰階閾值分割 (僅供合成測試圖，真實照片用 SAM2)
                            4. 模組2 ROI 選取工具
                            5. 模組3 影像對齊 (ORB+RANSAC / PCA+ICP + 比較)
                            6. 模組4 缺陷偵測 (僅用幾何座標)
                            7. 模組5 損耗% 計算 + 視覺化
                            8. segment_images() / run_pipeline() 整合流程 + CLI
sam2_segment.py           SAM2 分割核心: 模型載入/快取、點擊分割、EXIF 方向處理
gui.py                    整合式 GUI (唯一入口): 選圖→分割→框ROI→比對，一個視窗跑完
run_gui.bat               一鍵啟動 GUI (雙擊即可)
_find_sam2_python.bat     共用腳本: 自動尋找含 sam2 的 Python 環境
synthetic_data.py         合成測試圖產生器 (幾何驗收測試用)
test_pipeline.py          驗收測試腳本 (用閾值分割，不需要 GPU/SAM2 也能跑)
roi_defs/                 ROI 定義 json 輸出目錄
test_data/                 測試影像目錄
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

## 使用方式：雙擊 `run_gui.bat`

**整條流程都在同一個視窗完成**，不需要開其他程式。或用命令列：

```bash
python gui.py
```

視窗最上方有步驟進度列（`○` 未完成 / `✔` 已完成），照著做即可：

| 步驟 | 操作 |
|---|---|
| **1. 選影像** | 上方「瀏覽」分別選標準品與待測樣品 |
| **2. 標準品分割** | 在「標準品」分頁**左鍵點擊刀片** → 綠色輪廓出現 |
| **3. 樣品分割** | **可省略**（見下方「只點一張」）；要手動就切到「樣品」分頁左鍵點擊 |
| **4. 框選 ROI** | 回標準品分頁，勾「框選 ROI 模式」後拖曳出比對區域 |
| **5. 執行比對** | 按「執行比對」 |

### 只點一張圖就能跑完

步驟3 不用自己點。按 **「⚡ 自動找出樣品物體」**（或乾脆直接按「執行比對」），
程式會自動在樣品影像中找出與標準品對應的同一個物體：

1. 在樣品圖灑 8×8 個提示點，每點取 SAM2 的**全部**候選 mask
2. 用面積比例淘汰明顯不對的，再依形心+面積去重
3. `cv2.matchShapes` 形狀相似度粗排
4. 對前幾名跑真正的輪廓對齊，**用對齊殘差決定最終答案**

用殘差當判準是關鍵 —— 那正是我們真正在意的指標。實測從 18 個候選中選出正解，
殘差 **8.00px**，比人工點擊的 8.196px 還略好，耗時約 10 秒。

找不到夠像的物體時（殘差仍 > 30px）會直接報錯要你手動點，不會硬給一個錯答案。

> **為什麼不能直接沿用標準品的座標**：手持拍攝時物體位置不同。實測直接沿用會
> 讓殘差飆到 164px、損耗 197%（完全無效）。所以才需要上面這套形狀比對。

### 分割沒選對時的三個修正手段

都在同一個視窗，兩個分頁都能用：

- **右鍵點擊** = 排除多餘區域（可連續點多個，會累加）
- **「切換候選 mask」** = SAM2 一次給多個候選，在它們之間切換
- **「清除本張分割」** = 重來

> **為什麼需要這些**：SAM2 自評分數最高的 mask 不一定是你要的物體。實測中某個
> 點擊位置拿到 score=**0.9951** 的 mask，框的卻是「整片治具+刀片」而不是刀片本身。
> 面板上會即時顯示輪廓點數／面積／score／候選編號，方便判斷選對沒。

### 輸出

損耗%（大字）、對齊方法與殘差、缺陷區段數、偏差面積，以及視覺化疊圖
（標準品綠線 / 樣品紅線 / 缺陷橘線）。運算在背景執行緒進行，不會卡住視窗。
也可以「另存本張輪廓/遮罩」單獨匯出分割結果。

若對齊殘差 > 30px 會跳警告，提醒損耗% 不可信（通常代表兩張圖分割到的不是
同一個物體，或拍攝角度差異過大）。

GUI 只是 `main.run_pipeline()` 的操作介面，核心邏輯與 CLI 完全共用，
兩者算出的損耗% 一致（實測皆為 7.21%，對齊殘差 8.196px）。

## 對真實照片使用 Demo (CLI)

只點一張（樣品自動比對）：

```bash
python main.py --golden test_data/S__119775292_0.jpg --sample test_data/S__119775293_0.jpg --golden-click 604,1612 --roi roi_defs/blade_roi.json --roi-rect 400,1200,900,900 --out output/result.png
```

兩張都指定：

```bash
python main.py --golden test_data/S__119775292_0.jpg --sample test_data/S__119775293_0.jpg --golden-click 604,1612 --sample-click 907,1612 --roi roi_defs/blade_roi.json --roi-rect 400,1200,900,900 --out output/result.png
```

- `--golden-click x,y`: **必填**，點在標準品物體上的座標。可先用 GUI 點一下確認。
- `--sample-click x,y`: **可省略**。省略時會自動在樣品圖中比對出同一個物體
  （即「只點一張」，作法見上方 GUI 說明）。
- `--segmenter`: `sam2` (預設) 或 `threshold` (合成圖/乾淨單色背景，不需要 GPU)。
- `--roi`: ROI 定義 json 的讀取/儲存路徑。若檔案已存在，直接讀取沿用。
- `--roi-rect x,y,w,h`: 若 `--roi` 指定的檔案不存在，用這個矩形建立新的 ROI 並存檔。
  之後同一片刀的其他樣品都可以重複使用同一個 ROI 定義檔。
- `--method`: `auto` (預設，兩種對齊方法都跑，挑選殘差較小者)、`orb`、`icp`。

執行後會印出 SAM2 分割結果 (輪廓點數/score)、對齊方法與殘差、損耗% 摘要 JSON，
並在 `--out` 路徑輸出視覺化圖片。

> **判讀提醒**：先看「對齊殘差」再看損耗%。殘差在個位數 px 才代表兩張輪廓確實
> 對上了；若殘差高達數十甚至上百 px，多半是某張圖分割到錯的物體，此時的損耗%
> 沒有意義。實測用錯的 `--sample-click` 會得到殘差 164px / 損耗 197%（無效），
> 改成正確的點後變成殘差 8.2px / 損耗 7.21%（合理）。

## 沒有 CUDA GPU / 連不到官方權重時的 SAM2 後端 (`sam2_ultralytics.py`)

`sam2_segment.py` 走 Meta 官方 `sam2` 套件 + `sam2.1_hiera_*.pt`，權重只放在
`dl.fbaipublicfiles.com` 與 `huggingface.co`。受限網路環境 (雲端沙箱) 可能連不到這兩個
網域。Ultralytics 把**同一份 SAM 2.1 權重**重新封裝後放在 GitHub release，那條路通得過，
而且 **CPU 也能跑**（hiera-large 約 40 秒/張）。

```bash
pip install torch ultralytics
mkdir -p checkpoints
curl -L https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_l.pt -o checkpoints/sam2.1_l.pt
```

```python
from sam2_ultralytics import Sam2UltralyticsSegmenter
seg = Sam2UltralyticsSegmenter()
result = seg.segment_from_click("photo.jpg", 1000, 1600,
                                exclude_points=[(1480, 2620)],  # 相當於 GUI 右鍵排除
                                work_scale=0.25)
```

> **踩過的坑**：ultralytics 把 `points` 的 shape `(N,2)` 解讀成「N 個各自獨立的物體」，
> 負向點 (`label=0`) 會被當成另一個物體而**完全失效**。必須包成 `(1,N,2)`
> （即 `points=[[p1, p2]], labels=[[1, 0]]`）才是「同一個物體的多個提示點」。

## 不需要 GPU 的彩色分割 (`color_segment.py`)

實拍照片裡「陶瓷片 / 白牆 / 金屬治具」的**亮度**非常接近，灰階閾值切不開；但陶瓷片
是**暖色 (偏黃)**，白牆與治具都是中性偏冷色。`color_segment.segment_ceramic()` 因此改用
LAB 的 `b*` 通道 (藍↔黃) 門檻 + 形態學 + 最大連通元件，就能在**沒有 GPU / 不載入 SAM2**
的情況下穩定切出陶瓷片，之後的對齊、缺陷判定、損耗% 完全沿用 `main.py` 既有流程。

## 實拍測試: IMG_5544 (標準品) vs IMG_5545 (瑕疵品)

```bash
python run_photo_test.py                       # SAM2 分割 + 波浪工作邊 ROI
python run_photo_test.py --roi left            # SAM2 分割 + 左上斜邊 ROI (瑕疵所在)
python run_photo_test.py --segmenter color     # 改用彩色門檻分割做對照
```

分割在**原圖解析度**下做（邊界最準），之後才把影像與遮罩一起縮到 1/4 交給幾何流程。
兩張都是單點提示；標準品那張多加一個排除點，把底部圓形凸耳排掉（不然會在凸耳處
誘發假缺陷）。

| ROI / 分割 | 對齊殘差 | 缺陷區段 | 最大偏差 | 損耗% |
|---|---|---|---|---|
| 波浪工作邊 / SAM2 | 2.00 px | 1 | 3.63 px | 0.14 % |
| **左上斜邊 / SAM2** | 2.00 px | **2** | **5.57 px** | **1.02 %** |
| 波浪工作邊 / color | 3.49 px | 6 | 14.65 px | 2.76 % |

**結論**：這片樣品的缺角在**左上斜邊**（外觀上還帶一道細裂紋），波浪工作邊幾乎沒有損耗。
彩色門檻分割在波浪邊會被陰影與治具反光帶偏，多報了幾段假缺陷；換成 SAM2 之後
殘差從 3.49px 降到 2.00px，假缺陷消失 —— 分割品質直接決定缺陷判定的可信度。

輸出三張圖到 `output/`（檔名帶分割方式與 ROI）: 輪廓疊圖、直接畫在照片上的缺陷標註
(`_photo.png`)、分割檢查圖 (`_seg.png`)。座標系是原圖縮小 1/4 後的像素，
`loss%` 尚未做實體尺寸校正 (見 `reference_depth_px`)。

## 核心設計原則

- **分割用 SAM2，比對用幾何**：SAM2 只負責「把待測物體從背景切出來」這一步，
  切出來之後的對齊、缺陷判定、損耗計算完全是幾何運算，不碰像素顏色。
  這個分工讓分割能應付複雜背景，同時保留「汙漬不會被誤判」的原始設計原則。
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
- **一次呼叫跑完分割+對齊+比對**：`run_pipeline()` 是唯一的整合入口，內部依序呼叫
  `segment_images` (SAM2 或閾值) → ROI 建立/讀取 → `compare_and_align` →
  `transform_points` → `detect_defects` → `compute_loss_percent` → `visualize_result`；
  `main.py` 也可以直接當函式庫 `import` 使用 (`from main import run_pipeline`)。
- **EXIF 方向統一處理**：手機照片常帶 EXIF Orientation 標籤。`sam2_segment.load_image_bgr()`
  在載入時就把方向轉正，確保顯示、點擊座標、分割、輪廓都在同一個座標系下。

## 已知限制與後續工作

- **自動比對每次約需 10 秒**（8×8 網格提示 + 對齊評估）。若之後改用固定治具拍攝
  且物體位置穩定，可改用更省的作法（例如縮小搜尋範圍，或用 SAM2 的 video
  predictor 在多張影像間傳播遮罩）。`AutoMatchConfig.grid_n` 可調。
- **SAM2 的 mask 無法只靠座標重現**：在某個 mask 的形心重新提示，SAM2 往往回傳
  另一個 mask。因此 GUI 是把已確認的分割結果整個傳給 `run_pipeline`
  (`golden_result` / `sample_result`)，而不是只傳座標讓它重算，
  以確保畫面上看到的綠線就是實際拿去比對的輪廓。
- **目前的測試照片不是「同一片刀的標準品 vs 樣品」**，而是不同刀片的手持照片，
  因此算出的 7.21% 只驗證了流程可跑通，不代表真實損耗。要做真正的驗收，需要
  同一片刀在固定治具下拍的標準品照 + 已知缺角的樣品照。
- **損耗% 公式尚未用實測數據校正**：`reference_depth_px` 目前是預設值，
  需要依實際刀刃尺寸校正（見下方參數表）。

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
