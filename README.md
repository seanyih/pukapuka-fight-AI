# pukapuka-fight-AI

手遊內「人機小遊戲」（動物將棋型，3x4 / 4x4）的 AI 助手。

> ⚠️ 本工具定位是**對遊戲內 CPU 的任務輔助**，請勿用於對人戰。

## 目前進度：Checkpoint 1

| 項目 | 狀態 |
| --- | --- |
| 規則引擎（C++，3x4 / 4x4 參數化，最大 8x8） | ✅ 與參考工具 JS、clausecker 引擎交叉驗證 0 不一致 |
| 3x4 完整求解表（可查詢，精確解） | ✅ `probe` / `analyze` 介面，與 clausecker 原程式 0 不一致 |
| 4x4（及 3x4）Alpha-Beta 搜尋 | ✅ 迭代加深 PVS + Zobrist 置換表 + 靜態搜尋 + MultiPV |
| AlphaZero 訓練套件 | ✅ `training/`（README 寫明輸入 / 輸出 / 依賴），已在 CPU 上端到端跑通 |
| 網頁版 GUI（WebAssembly 引擎 + AlphaZero 推理 + Alpha-Beta 輔助） | ✅ `web/`，見 [web/README.md](web/README.md) |
| PC 版（Electron / 原生） | ⏳ 下一階段 |

各項驗證數據見 [docs/validation.md](docs/validation.md)。
GUI / 前端開發者請看 [docs/ENGINE_API.md](docs/ENGINE_API.md)（三種解法引擎的入口、資料結構、呼叫方式）。

> 命名注意：程式中棋盤寫作 `欄x列`。遊戲的「3x4」= `4x3`（4 欄 × 3 列，與參考工具「橫4 × 縱3」相同），
> 「4x4」= `4x4`。

## 目錄

```
engine/            C++ 規則引擎、評價函數、alpha-beta、NN 編碼、批次 MCTS
tablebase/         3x4 求解表包裝（內含 clausecker/dobutsu，BSD 授權）
tools/             CLI（pukapuka）、基準測試（bench_search）
crossval/          交叉驗證腳本（參考工具 JS、clausecker）
training/          AlphaZero 訓練套件（Python + PyTorch）→ 見 training/README.md
web/               網頁版 GUI（靜態網站，可直接放上 GitHub Pages）→ 見 web/README.md
docs/              rules.md、tablebase.md、encoding.md、validation.md
```

## 建置（C++ 引擎與 CLI）

Linux / WSL / macOS：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build -j
```

```bash
ctest --test-dir build
```

Windows（Visual Studio 2022）：同樣的 `cmake` 指令即可（產生求解表的功能除外）。
可選依賴：liblzma（讀取 `dobutsu.tb.xz`）；沒有的話用未壓縮的 `dobutsu.tb`。

### 產生 3x4 求解表（約 1 分鐘，167,527,962 bytes）

```bash
build/pukapuka gentb --out dobutsu.tb --threads 4
```

## 使用（CLI，GUI 之前的暫時介面）

3x4 精確解（有求解表時自動使用；也可設環境變數 `PUKAPUKA_TB=dobutsu.tb`）：

```bash
build/pukapuka analyze --start 4x3 --tb dobutsu.tb
```

```
[tablebase (exact)] value for side to move: L78
   1. 1a2a     2一イルカ   L78   opp-good-replies 1/4
   2. 1b2a     2一リーダー L78   opp-good-replies 2/4
   ...
```

`L78` = 最佳應對下 78 手後輸；`W13` = 13 手內必勝；`D` = 和。`opp-good-replies 1/4`
= 這手之後對手 4 種應手中只有 1 種能維持勝勢（越低越容易等到 CPU 失誤）。

4x4（或沒有求解表時）：alpha-beta 近似解：

```bash
build/pukapuka analyze --start 4x4 --time 2000 --multipv 5
```

指定局面與走法（記法見 [docs/rules.md](docs/rules.md)）：

```bash
build/pukapuka analyze --pos "4x4 D..d/LTtw/WTtl/D..d - S" --moves "2c3c 3b2b" --json
```

互動模式（下棋、`hint`、`go`、`undo`、`setup` …）：

```bash
build/pukapuka play --start 4x3 --tb dobutsu.tb
```

## 授權與素材

- 本專案程式碼：MIT（`LICENSE`）。
- `tablebase/third_party/dobutsu/`：© Robert Clausecker，BSD 2-clause。這段程式碼會被編進
  `pukapuka` CLI 與 Python 套件（`pukapuka_az._core`）。**散布原始碼或二進位檔（含 PC 版、wheel、
  產生的 `dobutsu.tb`）時，都必須附上 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。
  - `pukapuka licenses` 與 `python -c "import pukapuka_az; print(pukapuka_az.licenses())"` 會印出全文。
  - `cmake --install` 會把授權文字安裝到 `share/doc/`，Python wheel 也內含這些檔案。
- 參考工具（holodori-tools/pukapuka-guide-tool）的原始碼**未**收錄在本 repo；交叉驗證腳本在執行時才從網路讀取。
- 棋子圖片（imgur）原作者與授權不明；使用者正在洽詢授權或改用自製圖（GUI 階段處理）。
