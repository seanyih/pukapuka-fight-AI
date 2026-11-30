# `training/`：模型蒸餾（`pukapuka-az`）

Python 套件 `pukapuka-az`：C++ 引擎（規則、MCTS、精確表）透過 pybind11 編成 `pukapuka_az._core`，PyTorch 負責網路。

目前的模型都是**從精確表蒸餾**而來（`pk-distill`）：網路直接學精確解的勝 / 和 / 負、最佳手與剩餘手數，不需要自我對弈。
AlphaZero 自我對弈（`pk-train`）保留在套件中但目前不使用。

```
精確表（dobutsu.tb / *.pktb）→ pk-distill → checkpoints/best.pt → onnx/best.onnx → web/tools/onnx2pkn.py → web/models/*.pkn
```

## 1. 安裝

需要 Python 3.11+、C++17 編譯器、CMake 3.16+、CUDA 版 PyTorch。建議 Windows + WSL2：

```bash
sudo apt install -y build-essential cmake python3-venv
```

```bash
python3 -m venv ~/pk-venv && source ~/pk-venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
pip install "./training[onnx]"
```

測試：

```bash
python -m pytest training/tests -q
```

## 2. 準備精確表

- 3x4：產生 `dobutsu.tb`（約 40 秒，見 [tablebase/README.md](../tablebase/README.md)）

```bash
python -c "from pukapuka_az import core; core.Tablebase.generate('dobutsu.tb', 8)"
```

- 4x4：從 Release 下載 `4x4_W2D2T2.pktb`、`4x4_W2D4.pktb`（見 [tbgen/README.md](../tbgen/README.md)）。
  讀表會把整個檔案讀進 RAM（W2D2T2 需 13.1 GiB）。

## 3. 蒸餾

```bash
pk-distill --tb dobutsu.tb --config training/configs/4x3.toml --out runs/4x3-distill
```

```bash
pk-distill --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb --config training/configs/4x4.toml --out runs/4x4-distill
```

- 盤面大小、模型大小取自設定檔。對局一半從 `selfplay.start_positions` 開始、一半從「同子力的隨機局面」開始（`--random-starts 0.5`，預設）。
- 標籤：價值 = 精確勝 / 和 / 負；策略 = 勝局偏向最快勝、和局平均分給守和的手、敗局偏向最長抵抗並偏好「對手正確應手少」的手；剩餘手數 = 精確值。
- `train.patience` 次評估沒進步、跑滿 `--chunks`，或在 `--out` 目錄放一個 `STOP` 檔就停止。中斷後重下同一指令即可。
- 任何設定可用 `--set 區段.鍵=值` 覆寫，例如 `--set model.blocks=10 --set model.channels=128`。

輸出（`runs/<name>/`）：

| 檔案 | 內容 |
| --- | --- |
| `checkpoints/best.pt` | 最佳模型 |
| `onnx/best.onnx` + `best.json` | 最佳模型的 ONNX（編碼見 [docs/encoding.md](../docs/encoding.md)） |
| `log.jsonl` | 每個 chunk 的損失與求解表指標 |

## 4. 評估與放進網頁版

```bash
pk-eval --checkpoint runs/4x4-distill/checkpoints/best.pt --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb --tb-positions 2000 --random-starts 0.5
```

```bash
python3 web/tools/onnx2pkn.py runs/4x4-distill/onnx/best.onnx web/models/4x4.pkn
```

（3x4 同理，換成 `dobutsu.tb` 與 `web/models/4x3.pkn`；驗證轉換結果見 [web/README.md](../web/README.md)。）

## 附錄：AlphaZero 自我對弈（保留，目前不使用）

```bash
pk-train --config training/configs/smoke.toml
```

```bash
pk-train --config training/configs/4x4.toml
```

自我對弈訓練從 `runs/<board>/checkpoints/latest.pt` 自動續訓，`--set train.tablebase=...` 可用精確表當評估指標。
詳細參數見 `pukapuka_az/config.py` 與 `configs/*.toml` 的註解；舊版完整說明可在 git 歷史中找到。

## 目錄

```
pukapuka_az/
  distill.py    pk-distill：從精確表蒸餾
  evaluate.py   pk-eval：求解表指標、對戰評估
  export.py     pk-export：ONNX 匯出
  model.py      策略 / 價值 / 剩餘手數三頭殘差網路
  config.py     設定 dataclass + TOML 載入
  train.py, selfplay.py, replay.py, final.py, bench.py   AlphaZero 自我對弈（保留）
src/bindings.cpp  pybind11 綁定
configs/          4x3.toml、4x4.toml、smoke.toml
tests/            pytest
```
