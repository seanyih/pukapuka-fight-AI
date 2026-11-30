# AlphaZero 訓練套件（`training/`）

這個資料夾是一個獨立的 Python 套件 `pukapuka-az`：C++ 引擎（規則、批次 MCTS、alpha-beta、
3x4 求解表）透過 pybind11 編成 `pukapuka_az._core`，PyTorch 負責網路與訓練。

```
自我對弈（C++ 批次 MCTS，GPU 推理）→ 重播緩衝區 → 訓練 → checkpoint → 評估 → ONNX 匯出
```

---

## 1. 依賴（Dependencies）

| 項目 | 版本 | 用途 |
| --- | --- | --- |
| Python | 3.11 以上 | （設定檔使用標準庫 `tomllib`） |
| C++17 編譯器 | GCC 9+ / Clang 10+ / MSVC 2022 | 編譯 C++ 引擎 |
| CMake | 3.16 以上 | 由 pip 自動呼叫 |
| PyTorch | 2.1 以上，**CUDA 版** | 網路、訓練 |
| numpy | 1.24 以上 | |
| pybind11、scikit-build-core | （pip 自動安裝） | 建置 |
| onnx、onnxruntime | 選用 | 匯出 / 驗證 ONNX 模型 |

### 建議：Windows + WSL2（最省事）

1. Windows 端裝好最新 NVIDIA 驅動（WSL2 直接支援 CUDA，不需在 Linux 裡另裝驅動）。
2. PowerShell：`wsl --install -d Ubuntu`，重開後進入 Ubuntu。
3. Ubuntu 內：

```bash
sudo apt update && sudo apt install -y build-essential cmake python3-venv git
```

```bash
git clone <this repo> && cd pukapuka-fight-AI
```

```bash
python3 -m venv ~/pk-venv && source ~/pk-venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

（CUDA 版號請以 https://pytorch.org 的安裝指令為準。）

```bash
pip install "./training[onnx]"
```

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

最後一行應印出 `True`。

### 原生 Windows（也可以）

裝 Visual Studio 2022 Build Tools（勾選「使用 C++ 的桌面開發」）與 CMake、Python 3.11+，
在「x64 Native Tools Command Prompt」中執行同樣的 `pip install torch ...` 與 `pip install ".\training[onnx]"`。
（3x4 求解表的**產生**只能在 Linux/WSL/macOS 做；**讀取**在 Windows 也可以。）

---

## 2. 先跑冒煙測試（約 1 分鐘）

```bash
python -m pytest training/tests -q
```

```bash
pk-train --config training/configs/smoke.toml
```

會在 `runs/smoke/` 產生 checkpoint、log 與 ONNX。看到 `[it 2] ... vs AB score ...` 就代表整條管線正常。

---

## 3. 正式訓練

### 3x4（程式中稱 `4x3`：4 欄 × 3 列）

建議先產生求解表，訓練過程就能直接量測「跟完美解差多少」：

```bash
python -c "from pukapuka_az import core; core.Tablebase.generate('dobutsu.tb', 8)"
```

（約 1 分鐘，167,527,962 bytes；也可用 C++ CLI：`pukapuka gentb --out dobutsu.tb`。）

```bash
pk-train --config training/configs/4x3.toml --set train.tablebase=dobutsu.tb
```

### 3x4 的另一條路：直接從求解表學（蒸餾，建議用於網頁版 3x4 模型）

3x4 已有精確解，網路可以直接學「標準答案」，不需要自我對弈：

```bash
pk-distill --tb dobutsu.tb --config training/configs/4x3.toml --out runs/4x3-distill
```

- 每個 chunk 會從帶雜訊的對局中產生 20 萬個新局面，並用求解表標上答案：
  - 價值：精確的勝 / 和 / 負。
  - 策略：贏的局面偏向最快勝；和局平均分給守和的手；輸的局面偏向最長抵抗，並加權
    「對手只有少數正確應手」的手（等 CPU 失誤）。
  - 剩餘手數：精確值。
- 每個 chunk 後用與 `pk-train` 相同的求解表指標評估，輸出同樣的 `checkpoints/best.pt`、`onnx/best.onnx`。
  `train.patience` 次沒進步、跑滿 `--chunks`，或放 `STOP` 檔就停。
- 參考：本環境 CPU 上，0.1M 參數的小模型 13 秒（4 個 3 萬局面的 chunk）就達到
  policy `wdl_ok` 0.94、MCTS 0.967。在 GPU 上用預設模型應能高出許多。
- `pk-train`（自我對弈）的結果仍然有價值：可以量測純 AlphaZero 與標準答案的差距，
  作為訓練 4x4 之前的驗證。

### 4x4 挑戰局：從 pk-tbgen 的精確表蒸餾

4 子挑戰局的兩組子力都可以用 `pk-tbgen` 完整求解（見 `docs/tbgen.md`）。有了表之後：

```bash
pk-distill --tb 4x4_W2D2T2.pktb,4x4_W2D4.pktb --config training/configs/4x4.toml --out runs/4x4-distill
```

- 盤面大小取自設定檔。對局從 `selfplay.start_positions` 開始，沒有表覆蓋的開局（例如標準 6 子）會略過並提示。
- `--random-starts 0.5`（預設）：一半的對局改從「同子力的隨機局面」開始（任意擺法、持駒）。
  隨機局面直接從求解器的索引抽出，所以網路也能應付沒列出的新開局。另一半從列出的開局開始。
  3x4 也適用：`pk-distill --tb dobutsu.tb` 會從所有 3x4 標準子力的擺法中抽樣。
- `--eval-random-starts`（預設 = `--random-starts`）：驗證（挑選 best 模型的求解表指標）也用同樣的比例，
  一半的抽樣對局從 `train.eval_start_positions` 開始、一半從同子力的隨機局面開始，
  避免只對列出的開局過擬合。`log.jsonl` 的 `tablebase.random_positions` 是來自隨機局面的驗證局面數。
  `0` = 只用列出的開局（舊行為）。`pk-eval --random-starts 0.5` 可用同樣方式評估任何模型。
- 自我對弈訓練也能用這些表當精確指標：`--set train.tablebase=4x4_W2D2T2.pktb,4x4_W2D4.pktb`。
  有表覆蓋的評估開局會改用精確的最佳模型判定，其他情況維持對戰 gating。
- 讀表會把整個檔案讀進 RAM（子力組 A 13.1 GiB）。

### 4x4

```bash
pk-train --config training/configs/4x4.toml
```

### 子數較少的挑戰局（4 子、5 子開局等）

預設所有自我對弈都從標準 6 子開局開始。網路的輸入是逐子平面，看得懂任何子力組成，
但**沒在訓練中看過的開局，下得會比較差**（alpha-beta 不受影響）。兩種做法，可以同時使用：

- 已知挑戰局：在設定檔加 `selfplay.start_positions = ["4x4 D..d/LTtw/WTtl/D..d - S", "4x4 ...", ...]`。
  每局從清單中隨機選一個開始，要保留標準開局就把它也列進去。記法見 `docs/rules.md`。
- 未知挑戰局：`selfplay.reduced_start_prob = 0.3`、`selfplay.reduced_start_max_remove = 2`。
  30% 的對局在開始時，每方隨機拿掉 0–2 個非リーダー的子。

評估預設只用標準開局；用 `train.eval_start_positions` 把挑戰局也加入評估（見第 7 節）。

例：已記錄的 4 子挑戰局（第 1 欄由一到四：クジラ、リーダー、イルカ、イルカ；第 4 欄點對稱）：

```toml
[selfplay]
start_positions = ["4x4 D..d/LTtw/WTtl/D..d - S", "4x4 W..d/L..d/D..l/D..w - S"]
reduced_start_prob = 0.3

[train]
eval_start_positions = ["4x4 D..d/LTtw/WTtl/D..d - S", "4x4 W..d/L..d/D..l/D..w - S"]
```

在既有的 6 子模型上直接加這些設定續訓即可（不需要 `--fresh`，模型大小不變）。

- **會自動停止**（見第 7 節），不需要盯著；
- 中斷後**重下同一個指令就會從 `runs/<board>/checkpoints/latest.pt` 續訓**（`--fresh` 從頭開始）。
- 任何設定都可用 `--set 區段.鍵=值` 覆寫，例如 `--set selfplay.simulations=400 --set train.iterations=500`。

---

## 4. 輸入（Inputs）

| 輸入 | 說明 |
| --- | --- |
| `configs/4x3.toml`、`configs/4x4.toml` | 全部超參數（見第 6 節）。 |
| `dobutsu.tb`（選用，僅 3x4） | 求解表，只用來**評估**（不參與訓練，訓練完全靠自我對弈）。 |

不需要任何棋譜或外部資料。

## 5. 輸出（Outputs）— `runs/<board>/`

| 檔案 | 內容 |
| --- | --- |
| `checkpoints/best.pt` | **目前最佳模型**（見第 7 節） |
| `checkpoints/latest.pt` | 最新的網路 + optimizer + 設定（續訓用） |
| `checkpoints/iter_0010.pt`, … | 每 10 次迭代的快照 |
| `onnx/best.onnx` + `best.json` | 最佳模型的 ONNX（給 PC / 網頁版推理；編碼見 `docs/encoding.md`） |
| `onnx/latest.onnx` + `latest.json` | 最新模型的 ONNX |
| `onnx/model_0010.onnx`, … | 每 `export_every` 次迭代的匯出 |
| `log.jsonl` | 每次迭代一行 JSON（見下表） |
| `best.json` | 最佳模型是第幾次迭代、指標、連續幾次沒進步 |
| `replay.npz` | 重播緩衝區（續訓用，可刪） |
| `config.json` | 實際使用的完整設定 |

**訓練完請把以下檔案傳回給我**：`onnx/best.onnx`、`onnx/best.json`、`checkpoints/best.pt`、`best.json`、`log.jsonl`。

`log.jsonl` 欄位：

| 欄位 | 意義 |
| --- | --- |
| `games`, `samples`, `avg_plies` | 這次迭代的自我對弈量與平均手數 |
| `self_wins`, `opp_wins`, `draws` | 自我對弈結果（3x4 理論上後手必勝，訓練後期 `opp_wins` 應偏多） |
| `sims_per_s` | MCTS 模擬速度 |
| `policy_loss`, `value_loss`, `value_acc`, `moves_left_loss` | 訓練損失 |
| `vs_alphabeta.score` | 對 alpha-beta（固定節點數）的得分率，0–1 |
| `tablebase.policy_wdl_ok` | （3x4）網路 policy 第一選擇維持理論結果的比例。只算「有某一手會改變結果」的局面；敗局裡每一手都「維持敗局」，不計入 |
| `tablebase.*_wdl_ok_all` | 同上，但包含所有局面（舊版的 wdl_ok，數字會偏高） |
| `tablebase.mcts200_wdl_ok`, `..._dtm_opt`, `..._resistance` | （3x4）加上 MCTS 後的同樣指標、DTM 最佳率、敗局抵抗長度 |
| `tablebase.value_ok` | （3x4）value head 勝/和/負判斷正確率 |
| `vs_best.score` | 對目前最佳模型的得分率（沒有求解表時用來決定是否升級） |
| `new_best` | 這次評估是否產生新的最佳模型 |
| `stopped` | 自動停止時的原因（最後一行） |

## 6. 主要設定

| 鍵 | 3x4 預設 | 4x4 預設 | 說明 |
| --- | --- | --- | --- |
| `model.blocks` / `model.channels` | 4 / 64 | 6 / 96 | 殘差塊數 / 濾波器數（約 0.37M / 1.1M 參數） |
| `selfplay.slots` | 2048 | 2048 | 同時進行的對局數；每次 GPU 推理的 batch = slots / pipelines |
| `selfplay.pipelines` | 2 | 2 | 2 = CPU 樹搜尋與 GPU 推理重疊 |
| `selfplay.threads` | 0 | 0 | 樹搜尋的 CPU 執行緒數（0 = 全部核心減一） |
| `selfplay.simulations` | 200 | 300 | 每步 MCTS 模擬數 |
| `selfplay.full_search_prob` | 1.0 | 1.0 | <1 啟用 playout-cap randomization（KataGo） |
| `train.games_per_iteration` | 2048 | 2048 | 每次迭代的自我對弈局數 |
| `train.sample_reuse` | 4 | 4 | 每個新樣本平均被訓練幾次 |
| `train.replay_window` | 400k | 800k | 重播緩衝區大小 |
| `train.lr` | 1e-3 | 1e-3 | AdamW 學習率 |
| `selfplay.moves_left_weight` | 0.1 | 0.1 | moves-left 加成：贏時選短、輸時選長（見 docs/encoding.md），0 = 關閉 |
| `train.moves_left_loss_weight` | 0.1 | 0.1 | moves-left head 的損失權重 |
| `train.eval_every` | 5 | 5 | 每幾次迭代評估一次（對 alpha-beta、3x4 求解表、最佳模型） |
| `train.patience` | 8 | 8 | 連續幾次評估沒進步就停止（0 = 不停） |
| `train.gate_games` / `gate_threshold` | 100 / 0.55 | 100 / 0.55 | 對最佳模型的對戰局數 / 升級門檻 |
| `train.target_tb_wdl_ok` | 0 | — | 3x4：達到這個 MCTS wdl_ok 就停止（0 = 不用） |

## 7. 自動評估、最佳模型與停止條件

每 `train.eval_every`（預設 5）次迭代自動評估一次，結果寫進 `log.jsonl`，並維護「目前最佳模型」：

| 情況 | 「最佳」的判定 |
| --- | --- |
| 3x4 且有設定 `train.tablebase` | 固定的一組 `tb_positions` 個求解表局面上，`MCTS wdl_ok + 0.2 × resistance + 0.1 × dtm_opt` 創新高 |
| 其他情況（4x4，或沒有求解表的 3x4） | 與目前的 `best.pt` 對戰 `gate_games` 局（各半先後手），得分率 ≥ `gate_threshold`（0.55） |

每次評估也會與 alpha-beta 對戰（`vs_alphabeta.score`），只用來監控，不參與最佳模型判定。

注意事項：
- 4x4 只看 `vs_best.score`（對目前 `best.pt` 的得分率，和局算 0.5）。例如 `vs best 0.53`
  表示比最佳模型略強，但沒達到 0.55 的門檻，所以顯示 no improvement。
  只要還沒升級，比較對象就一直是同一個舊 best，所以分數可能逐次上升（0.48 → 0.51 → 0.54）卻都還沒升級。
- **自我對弈永遠使用最新的模型**，「沒有進步」不會拖慢訓練，只影響 `best.pt` 與 patience 停止條件。
- 對戰是「成對開局」：每個隨機開局（`train.eval_opening_plies`，預設最多 4 手）都用兩種顏色各下一次，
  log 中的 `score_95` 是得分率的粗略 95% 區間。100 局大約 ±0.05，所以 0.55 的門檻只是「有點把握」。
  想要更穩：`train.gate_games=200`（區間約 ±0.035），或把 `train.patience` 調大到 12–16。
- **最終 gate（沒有求解表的訓練，例如 4x4）**：訓練結束時自動執行。
  - 候選者有兩個：`runner_up.pt`（上次升級以來 `vs_best` 最高、但沒達門檻的模型），以及 `latest.pt`。
  - 各自與 `best.pt` 下 `train.final_gate_games`（預設 400）局成對開局的對戰。
  - 得分 ≥ `train.final_gate_threshold`（預設 0.52）就取代 `best.pt` 與 `onnx/best.onnx`。
  - 結果寫進 `final_gate.json`。用 Ctrl+C 中斷後，可以手動執行：`pk-final --run runs/4x4`。
- `train.eval_start_positions = [...]`：評估對戰（vs alpha-beta、gating、最終 gate）使用的開局，
  空 = 只用標準開局。若訓練了挑戰局，建議把標準開局與挑戰局都列進來。

新的最佳模型會存成 `checkpoints/best.pt` 與 `onnx/best.onnx` + `best.json`；狀態記在 `best.json`。

**訓練在以下任一情況會自動結束：**

1. 跑滿 `train.iterations` 次迭代。
2. 連續 `train.patience`（預設 8）次評估都沒有產生新的最佳模型。
   預設 eval_every=5，相當於 40 次迭代沒有進步。設 0 = 不使用這個條件。
3. （3x4 + 求解表）MCTS `wdl_ok` ≥ `train.target_tb_wdl_ok`（預設 0 = 不使用）。
4. 在 `runs/<board>/` 放一個名為 `STOP` 的檔案。目前這次迭代跑完就會停下，`STOP` 會自動刪除。

直接按 Ctrl+C 也安全：checkpoint 與 replay 都是原子寫入，重下同一指令就能續訓（只損失進行中的那次迭代）。
如果想在自動停止之後繼續訓練，把 `train.patience` 調大（或設 0）再重下指令即可。

## 8. 手動評估與匯出

```bash
pk-eval --checkpoint runs/4x3/checkpoints/best.pt --tb dobutsu.tb --tb-positions 2000
```

```bash
pk-eval --checkpoint runs/4x4/checkpoints/best.pt --vs alphabeta --games 200 --ab-nodes 50000
```

```bash
pk-eval --checkpoint runs/4x4/checkpoints/best.pt --vs runs/4x4/checkpoints/iter_0100.pt --games 200
```

```bash
pk-export --checkpoint runs/4x4/checkpoints/best.pt --out model_4x4.onnx
```

`--vs` 可用 `alphabeta`、`random`、`tablebase`（3x4，需 `--tb`）或另一個 `.pt`。

## 9. 效能調整與時間估計

### 先量測：`pk-bench`

```bash
pk-bench --board 4x3
```

```bash
pk-bench --board 4x4
```

它會印出兩件事：
1. 各種模型大小 × batch 大小下，GPU 每秒能算幾個局面（含 CPU↔GPU 傳輸）。
2. C++ 樹搜尋在你的 CPU 上的速度（用假網路，1 執行緒與全部執行緒）。

### 怎麼調

- **自我對弈速度 ≈ min(GPU 在 batch = `slots / pipelines` 時的 evals/s, CPU 樹搜尋 sims/s)**，
  再扣掉 Python 每批的固定開銷。
- 小網路的 batch 很小時，GPU「使用率 100%」只代表一直有 kernel 在跑，算力其實沒有用滿。
  瓶頸是每批的固定開銷（kernel 啟動、同步），所以 **batch 越大越划算**。
  預設 `slots = 2048`（每批 1024）。VRAM 夠的話可以試 4096。
- 樹搜尋已多執行緒化（`selfplay.threads`，0 = 全部核心減一）。
- 自我對弈現在是**連續**的：一次迭代結束時，還沒下完的對局會帶到下一次迭代，不再等最後幾局。
  舊版每次迭代尾端的速度會掉到一半以下。
- `games_per_iteration` 最好 ≥ `slots`。比 `slots` 小也能跑，只是每局會橫跨好幾次迭代。

### 模型可以再大嗎？

可以，而且在 batch 夠大時，模型變大的代價通常比參數量增加的比例小很多。請看 `pk-bench` 的表：
選「batch = slots/pipelines 那一欄仍有足夠 evals/s」的最大模型。

| 棋盤 | 預設 | 可以試 | 備註 |
| --- | --- | --- | --- |
| 4x3 | 4×64（0.37M） | 6×128（1.9M） | 先用預設跑完一次。若 `tablebase.mcts200_wdl_ok` 停在 98–99% 以下，再換大模型比較 |
| 4x4 | 6×96（1.1M） | 8×128、10×128（約 2.5–3M） | 4x4 較複雜，比較值得加大 |

網頁版的體積上限（約 20 MB）大約對應 fp16 下 10M 參數，以上都在範圍內。
用 `--set model.blocks=6 --set model.channels=128` 改大小。模型大小不同時，要搭配 `--fresh`
或新的 `out_dir`，舊 checkpoint 無法載入不同大小的模型。

### 時間估計（粗估，請以 `log.jsonl` 實測為準）

- 前幾次迭代每局只有 10–20 手；之後對局會變長（3x4 最佳對局約 78 手），
  每次迭代的模擬數會從約 500 萬增加到 2000–3000 萬。
- 舊版在 4070 Ti 上約 9 萬模擬/秒（含尾端），對應 3x4 每次迭代 1–5 分鐘，150 次約 4–10 小時。
- 新版（連續自我對弈 + 大 batch + 多執行緒）預期快 2–4 倍，150 次約 1–4 小時。
  通常會因 `patience` 提早停止。
- 4x4：每局較長、模擬數較多（300），預期是 3x4 的 3–5 倍時間。

## 10. 目錄結構

```
training/
  pyproject.toml, CMakeLists.txt   建置設定（會一起編譯 ../engine、../tablebase）
  src/bindings.cpp                 pybind11 綁定
  pukapuka_az/
    config.py    設定 dataclass + TOML 載入
    model.py     策略/價值雙頭殘差網路（WDL value head）
    selfplay.py  驅動 C++ BatchMcts 的連續自我對弈
    bench.py     硬體基準測試（pk-bench）
    distill.py   3x4 從求解表蒸餾（pk-distill）
    replay.py    重播緩衝區
    train.py     主訓練迴圈（pk-train）、最佳模型選擇、停止條件
    evaluate.py  對戰評估、3x4 求解表準確率（pk-eval）
    export.py    ONNX 匯出（pk-export）
    checkpoint.py
  configs/       4x3.toml、4x4.toml、smoke.toml
  tests/         pytest
```
