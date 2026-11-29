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

### 4x4

```bash
pk-train --config training/configs/4x4.toml
```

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
| `checkpoints/latest.pt` | 最新的網路 + optimizer + 設定（續訓用） |
| `checkpoints/iter_0010.pt`, … | 每 10 次迭代的快照 |
| `onnx/latest.onnx` + `latest.json` | 給 PC / 網頁版推理的模型與中繼資料（編碼見 `docs/encoding.md`） |
| `onnx/model_0010.onnx`, … | 每 `export_every` 次迭代的匯出 |
| `log.jsonl` | 每次迭代一行 JSON（見下表） |
| `replay.npz` | 重播緩衝區（續訓用，可刪） |
| `config.json` | 實際使用的完整設定 |

**訓練完請把以下檔案傳回給我**：`onnx/latest.onnx`、`onnx/latest.json`、`log.jsonl`、`checkpoints/latest.pt`。

`log.jsonl` 欄位：

| 欄位 | 意義 |
| --- | --- |
| `games`, `samples`, `avg_plies` | 這次迭代的自我對弈量與平均手數 |
| `self_wins`, `opp_wins`, `draws` | 自我對弈結果（3x4 理論上後手必勝，訓練後期 `opp_wins` 應偏多） |
| `sims_per_s` | MCTS 模擬速度 |
| `policy_loss`, `value_loss`, `value_acc` | 訓練損失 |
| `vs_alphabeta.score` | 對 alpha-beta（固定節點數）的得分率，0–1 |
| `tablebase.policy_wdl_ok` | （3x4）網路 policy 第一選擇維持理論結果的比例 |
| `tablebase.mcts200_wdl_ok`, `..._dtm_opt`, `..._resistance` | （3x4）加上 MCTS 後的同樣指標、DTM 最佳率、敗局抵抗長度 |
| `tablebase.value_ok` | （3x4）value head 勝/和/負判斷正確率 |

## 6. 主要設定

| 鍵 | 3x4 預設 | 4x4 預設 | 說明 |
| --- | --- | --- | --- |
| `model.blocks` / `model.channels` | 4 / 64 | 6 / 96 | 殘差塊數 / 濾波器數（約 0.37M / 1.1M 參數） |
| `selfplay.slots` | 512 | 512 | 同時進行的對局數 = 最大推理 batch。VRAM 不夠就調小 |
| `selfplay.pipelines` | 2 | 2 | 2 = CPU 樹搜尋與 GPU 推理重疊 |
| `selfplay.simulations` | 200 | 300 | 每步 MCTS 模擬數 |
| `selfplay.full_search_prob` | 1.0 | 1.0 | <1 啟用 playout-cap randomization（KataGo） |
| `train.games_per_iteration` | 2048 | 2048 | 每次迭代的自我對弈局數 |
| `train.sample_reuse` | 4 | 4 | 每個新樣本平均被訓練幾次 |
| `train.replay_window` | 400k | 800k | 重播緩衝區大小 |
| `train.lr` | 1e-3 | 1e-3 | AdamW 學習率 |
| `train.eval_every` | 5 | 5 | 每幾次迭代評估一次（對 alpha-beta、3x4 求解表） |

## 7. 評估與匯出（手動）

```bash
pk-eval --checkpoint runs/4x3/checkpoints/latest.pt --tb dobutsu.tb --tb-positions 2000
```

```bash
pk-eval --checkpoint runs/4x4/checkpoints/latest.pt --vs alphabeta --games 200 --ab-nodes 50000
```

```bash
pk-eval --checkpoint runs/4x4/checkpoints/latest.pt --vs runs/4x4/checkpoints/iter_0100.pt --games 200
```

```bash
pk-export --checkpoint runs/4x4/checkpoints/latest.pt --out model_4x4.onnx
```

`--vs` 可用 `alphabeta`、`random`、`tablebase`（3x4，需 `--tb`）或另一個 `.pt`。

## 8. 時間與效能（估計，需實測）

- 本環境（4 核 CPU、無 GPU）冒煙測試：小網路約 1.2–1.5 萬模擬/秒，瓶頸是 CPU 推理。
- 在 4070 Ti 上瓶頸預期會轉到 C++ 樹搜尋（目前每個 pipeline 單執行緒）。若 `sims_per_s`
  偏低、GPU 使用率不到一半，可把 `selfplay.pipelines` 調到 3–4。
- 粗估：3x4 一次迭代（2048 局 × 約 40 手 × 200 模擬 ≈ 1600 萬次模擬）數分鐘；150 次迭代約半天。
  4x4 約為數倍。**這些都是估計值**，請以 `log.jsonl` 的實測為準，並把結果傳回給我調整。

## 9. 目錄結構

```
training/
  pyproject.toml, CMakeLists.txt   建置設定（會一起編譯 ../engine、../tablebase）
  src/bindings.cpp                 pybind11 綁定
  pukapuka_az/
    config.py    設定 dataclass + TOML 載入
    model.py     策略/價值雙頭殘差網路（WDL value head）
    selfplay.py  驅動 C++ BatchMcts 的自我對弈
    replay.py    重播緩衝區
    train.py     主訓練迴圈（pk-train）
    evaluate.py  對戰評估、3x4 求解表準確率（pk-eval）
    export.py    ONNX 匯出（pk-export）
    checkpoint.py
  configs/       4x3.toml、4x4.toml、smoke.toml
  tests/         pytest
```
