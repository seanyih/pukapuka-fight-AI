# 神經網路輸入 / 輸出編碼（版本 `pukapuka-pvnet-2`）

訓練（Python）、PC 版與網頁版推理必須使用同一套編碼。權威實作：`engine/src/nn.cpp`。

## 標準座標系（canonical frame）

網路永遠從「輪到走的一方」的角度看棋盤：輪到後手時，把棋盤旋轉 180° 並交換顏色，
讓輪到走的一方看起來永遠是「先手、往欄號增加方向前進」。所以網路不需要「手番」平面。

`canonical(sq) = sq`（先手走）或 `rotate(sq) = (rows-1-r)*cols + (cols-1-c)`（後手走）。

## 輸入：`float32 [batch, 19, rows, cols]`

| 平面 | 內容 |
| --- | --- |
| 0–4 | 己方 リーダー、クジラ、イルカ、カメ、金カメ（1/0） |
| 5–9 | 對方 リーダー、クジラ、イルカ、カメ、金カメ（1/0） |
| 10–12 | 己方持駒 クジラ、イルカ、カメ 的數量 / 2（整面常數） |
| 13–15 | 對方持駒 同上 |
| 16 | 目前局面之前至少出現過 1 次（整面 1） |
| 17 | 目前局面之前至少出現過 2 次（下一次重複就判和） |
| 18 | 常數 1 |

## 輸出

- `policy_logits [batch, 11·n]`（n = rows·cols；4x3 = 132，4x4 = 176）
  - 盤上移動：`from_sq * 8 + dir`
  - 打入：`8n + hand_type * n + to_sq`（hand_type：0 クジラ、1 イルカ、2 カメ）
  - `dir`（標準座標系中的 (Δrow, Δcol)）：
    `0:(-1,-1) 1:(-1,0) 2:(-1,+1) 3:(0,-1) 4:(0,+1) 5:(+1,-1) 6:(+1,0) 7:(+1,+1)`，
    Δcol = +1 是前進方向。
  - 升變是強制的，不需要額外動作。非法動作要在 softmax 前遮掉（`legal_mask`）。
- `wdl_logits [batch, 3]`：輪到走的一方 勝 / 和 / 負。
- `value [batch]` = P(勝) − P(負)（ONNX 匯出時附帶，方便推理端使用）。
- `moves_left [batch]`：預估離終局還有幾手（ply），v2 新增。
  （v1 模型沒有這個輸出；推理端應視為 0，並關閉下面的加成。）

## 搜尋中的 moves-left 加成（MCTS）

勝負已經很明確（|Q| > `moves_left_threshold`，預設 0.5）時，在 PUCT 的 Q 上加一個小修正，
讓搜尋在贏的時候選短的路線、輸的時候選長的路線（最長抵抗）：

```
w     = min(1, (|Q| - threshold) / (1 - threshold))
bonus = -sign(Q) * w * moves_left_weight * tanh((M_child - M_ref) / moves_left_scale)
```

`M_child` 是子節點的平均預估剩餘手數，`M_ref` = 父節點平均 − 1。
預設 `moves_left_weight = 0.1`、`moves_left_scale = 20`。在 3x4 求解表上實測
（蒸餾的小模型、MCTS 100）：

| weight | 0 | 0.1 | 0.25 |
| --- | --- | --- | --- |
| DTM 最佳率 | 66.4% | 72.3% | 68.7% |
| 抵抗長度 | 0.873 | 0.888 | 0.895 |

`wdl_ok` 都是 0.958，不變。

## 對稱性

上下鏡射（row r ↔ rows-1-r）是規則的對稱，訓練時用作資料增強：輸入平面沿 rows 軸翻轉，
動作用 `mirror_permutation(cols, rows)` 置換（方向 Δrow 取負）。測試：`training/tests/test_core.py`。
