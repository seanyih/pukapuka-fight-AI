# 驗證與基準

## 1. 3x4 求解表

`build/test_tablebase dobutsu.tb 1000000`：

| 檢查 | 結果 |
| --- | --- |
| 檔案大小 | 167,527,962 bytes（xz `-4e` 壓縮後 27,730,596 bytes） |
| 產生時間 | 37.9 秒（4-core x86 CPU, no GPU） |
| 初始局面 | 先手 **L78**（後手必勝，78 手），與 Tanaka 2009 一致 |
| Bellman 一致性：`value(p) == max over moves(value(child))` | 1,000,000 局面（其中 273,809 個沒有立即勝），**0 失敗** |
| 鏡射（上下翻轉）不變性 | 同上 1,000,000 局面，**0 失敗** |
| 旋轉 180° + 交換顏色不變性 | 同上，**0 失敗** |
| 無法判定（回傳 None）的局面 | 29,718 / 1,000,000，全是隨機對局產生的「リーダー停在敵方底線」犯錯局面，CLI 退回 alpha-beta |

## 2. 4x4 挑戰局精確解（pk-tbgen）

| 檢查 | 結果 |
| --- | --- |
| 索引 ↔ 局面互為反函數、立即勝判定、子局面集合 vs 主規則引擎（`test_tbgen`） | 子力組 A、B、3x4 標準子力各 20,000 隨機局面：0 不一致 |
| 7 種小子力整表求解 vs 獨立的引擎建圖求解器（`test_tbgen`） | 逐局面 0 差異 |
| 用 pk-tbgen 從頭重解 3x4 標準子力，與 3x4 求解表逐局面比對 | **1,495,575,173 局面 0 差異**（含手數）；另有 72,350,791 個「リーダー站在敵方底線」的局面不在 3x4 表的定義域，不比對 |
| 子力組 B（`W2D4`）實際求解 | 554 秒（4-core x86 CPU, no GPU），67 輪，最長 133 手；200,000 隨機局面 Bellman 抽查 0 不一致 |
| 子力組 A（`W2D2T2`）實際求解 | 303 秒 (20-core x86 CPU, 4070 Ti)，69 輪，最長 138 手；輪到走的一方 勝 12,168,193,842 / 和 50,848,421 / 負 1,875,079,057（合計 14,094,121,320，與索引大小一致）；1,000,000 隨機局面 Bellman 抽查（`--verify`）0 不一致 |

## 3. 蒸餾模型（網頁版使用的 `web/models/*.pkn`）

<!-- TODO: 填入最終模型的數據（pk-eval 的求解表指標，random-starts 0.5） -->

| 模型 | 參數 | 訓練資料 | policy `wdl_ok` | MCTS `wdl_ok` | `dtm_opt` | resistance |
| --- | --- | --- | --- | --- | --- | --- |
| 3x4 (`4x3.pkn`) | 6x64 | `dobutsu.tb` | | | | |
| 4x4 (`4x4.pkn`) | 10x182 | `4x4_W2D2T2` + `4x4_W2D4` | | | | |

重現：

```bash
pk-eval --checkpoint runs/4x3-distill/checkpoints/best.pt --tb dobutsu.tb --tb-positions 2000 --random-starts 0.5
```

## 4. 其他測試

- `ctest --test-dir build`：規則引擎、`pk-tbgen` 索引與小子力整表比對。
- `python -m pytest training/tests -q`：動作編碼往返、合法手遮罩、鏡射 / 旋轉對稱、MCTS / Searcher 找到立即勝。
- `node web/tests/check_engine.mjs`：WebAssembly 推理與 onnxruntime 輸出一致。
