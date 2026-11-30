# `tablebase/`：3x4 完整求解表（clausecker/dobutsu 包裝）

## 來源與檔案

- 使用 [clausecker/dobutsu](https://github.com/clausecker/dobutsu) 的殘局表產生器與存取程式碼
  （已內含於 `tablebase/third_party/dobutsu/`，BSD 2-clause，散布時須保留 `COPYING`）。
- **散布 `dobutsu.tb` 時**（例如附在 PC 版裡），請一併附上 `THIRD_PARTY_NOTICES.md`：
  表是 clausecker 的程式產生的，而且讀表的程式本身就是 BSD 授權的程式碼。
- 產生（約 40 秒，兩種方式結果相同）：

```bash
python -c "from pukapuka_az import core; core.Tablebase.generate('dobutsu.tb', 8)"
```

```bash
build/pukapuka gentb --out dobutsu.tb --threads 8
```

  Windows 原生 MSVC 不支援產生（需 pthread barrier），請用 WSL 產生或直接拷貝（檔案與平台無關）。
- 大小：`dobutsu.tb` = 167,527,962 bytes（約 160 MiB），每個局面 1 byte。

## 編碼（讀 `dobutsutable.h` / `poscode.c` 後確認）

- 只存「先手（Sente）走」的局面：後手走的局面先旋轉 180° 並交換顏色。
- 左右鏡射正規化：先手 Lion 在右半邊（或在中線且後手 Lion 在某些位置）時鏡射。
- 索引 = `ownership × (255,280,704 / 64) + cohort.offset + cohort.size × lionpos + map`
  - `ownership`：6 個可換手棋子（2 ヒヨコ、2 キリン、2 ゾウ）各屬於誰 → 64 種，其中只有
    42 種存檔（其餘在查詢時用一步搜尋即時計算）。
  - `cohort`：哪些棋子在盤上、ヒヨコ是否升變 → 63 種。
  - `lionpos`：兩隻 Lion 的位置組合（正規化後 21 種）。
  - `map`：其餘棋子在剩下格子中的組合編號。
  - 總計 `POSITION_COUNT = 167,527,962` 筆。
- 每筆是 `signed char`：
  - `> 0`：勝，數值 = 到「吃王 / トライ」為止的**雙手數**（1 = 這手就能贏）。
  - `0`：和（雙方都無法強制獲勝）。
  - `< 0`：負，`-1` = 不管怎麼走對方下一手都能贏。
  - 換算成「手數（ply，含決勝的那一手）」：勝 `2e-1`、負 `-2e`。初始局面 = 先手 **L78**
    （78 手後被吃王或被トライ），與 Tanaka 2009「後手必勝」一致。
- 表**不考慮重複局面**：和棋 = 無限對局。重複判和規則下勝負值相同（勝方的最短勝利路線
  不會重複局面），所以 W/D/L 與步數在本遊戲中依然正確。

## 本遊戲局面 → 表索引（`tablebase/src/tablebase.cpp`）

- 只適用於 `4x3` 且棋子組成恰好是「每方 1 リーダー + 全場 2 クジラ、2 イルカ、2 カメ（含金カメ、持駒）」
  的局面（從初始局面出發的實戰局面都是如此）。其他局面回傳「不適用」，由 alpha-beta 處理。
- 座標：我們的 `(row r, col c)` ↔ clausecker 格子 `c * 3 + r`（rank = 欄、file = 列）。
  不需要額外鏡射（表內部會做）。
- 棋子：カメ/金カメ → ヒヨコ槽 0,1（金カメ設 promotion bit）；イルカ → キリン槽 2,3；
  クジラ → ゾウ槽 4,5；先手リーダー → 槽 6、後手 → 槽 7。持駒 = `IN_HAND | owner`。
- **表外局面**：clausecker 的局面定義排除了「Lion 站在敵方底線上」的局面
  （`position_valid()` 直接判為不合法）。在本遊戲的規則（`TryRule::LeaderMove`）下，這種局面只會
  在對手犯錯之後出現：リーダー走進底線時被攻擊、但對手沒有吃掉它。`probe()` 遇到時改用我們自己的
  規則往下搜尋（遞迴、最多 8 層）。若因為リーダー可以一直停在底線而解不出來，就回傳「不適用」。
  CLI 這時會自動退回 alpha-beta，並標示 approximate。
  實測：純隨機對局的 1,000,000 個局面中約 3%（29,718）屬於這種情況；從近似最佳對局取樣時，
  這種局面幾乎不會出現。

## 介面

C++（`pukapuka/tablebase.hpp`）：

```cpp
pk::Tablebase3x4 tb;  tb.load("dobutsu.tb");
std::optional<pk::TbValue> v = tb.probe(pos);    // {wdl: +1/0/-1, plies}
std::vector<pk::TbMoveInfo> a = tb.analyze(pos); // 所有合法手，最佳在前
```

Python（`pukapuka_az.core.Tablebase`）：`probe(pos) -> (wdl, plies) | None`、
`analyze(pos, reply_stats=False) -> [ {move, wdl, plies, opp_replies, opp_good_replies}, ... ]`。

`analyze()` 的排序：快勝 > 慢勝 > 和 > 慢負（最長抵抗）> 快負；同值時「對手好應手比例較低」的
在前。`opp_good_replies / opp_replies` = 這手之後，對手有幾手能維持其最佳結果（勝/和/負類別），
比例越低，CPU 犯錯的機會越大 —— 對「先手必敗、等對手失誤」的使用情境很有用。

CLI：`pukapuka analyze --start 4x3 --tb dobutsu.tb`（也可用環境變數 `PUKAPUKA_TB`）。
找不到表檔時自動退回 alpha-beta，並標示「approximate」。

## 驗證

見 [docs/validation.md](../docs/validation.md)：Bellman 一致性 1,000,000 局面、鏡射 / 旋轉不變性、
與 clausecker 自己的 `dobutsu` 程式比對 30,000 局面，全部 0 不一致。

## 4x4

4x4 的挑戰局（每方 4 子）由本專案自己的求解器 `pk-tbgen` 解出，見 [tbgen/README.md](../tbgen/README.md)。
