# pukapuka-fight-AI

**繁體中文** | [English](README.en.md) | [日本語](README.ja.md)

本repo求解 Hololive Dreams 的小遊戲「漂漂大亂鬥」(ぷかぷかファイト)。該遊戲是「動物將棋」的變體。我們提供三種配置下的精確表，以及蒸餾過後，可在瀏覽器上運行的輕量AI。

**網頁版：<[https://seanyih.github.io/pukapuka-fight-AI/](https://pukapuka-fight.sean9212.workers.dev/)>**

> ⚠️ 本工具僅供單人任務、人機對戰與自我練習，**請勿用於連線對戰**。

## 核心貢獻

### 1. 強解決 (Strongly solve) 漂漂大亂鬥。
1. 3x4: 由 Tanaka 2009 解決，標準開局下先手 78 手負。本repo使用 clausecker/dobutsu 的獨立實作：利用對稱性與組合索引，每個局面只佔 1 byte，全表約 160 MB。
2. 4x4: 遊戲中僅出現每方 4 子，兩種子力組 `W2D2T2` 和 `W2D4`
  1. 自製求解器 `pk-tbgen`（CPU / CUDA）
  2. 兩種子力組的精確解已放在release。表的索引方式（對稱縮減、組合索引、每局面 1 byte）沿用 clausecker 的設計，解壓後各約 13.1 GB / 600 MB；以 xz 壓縮後各約 800 MB / 50 MB。

### 2. 輕量AI模型
1. **AlphaZero 模型**: 從精確表蒸餾，網頁版直接在瀏覽器推理。
2. **Alpha-Beta 搜尋**: 迭代加深 PVS，用於證明短手數內的必勝 / 必敗
3. **蒸餾工具** （`pk-distill`）: 任何有精確表的子力組，都能訓練出模仿精確解的網路，但超過4子的4x4，其精確表大小會暴增。
4. **AlphaZero 訓練**: 當4x4棋盤出現超過4子，就無法使用蒸餾。此時可以用`pk-train`訓練模型。3x4下，同樣大小的模型透過訓練，可達與精確表98.8%一致性。(蒸餾可達99.8%)

## 網頁版使用方式

<!-- TODO：截圖 -->
- 對局模式：點棋子 → 點目標格；藍色箭頭 = 我方最佳手，橘色 = 對手
- 擺放模式：自由擺放棋子與持駒，建立任意局面
- AlphaZero 面板：最佳手、局勢、剩餘手數；「確認」直接走出該步
- Alpha-Beta 輔助：在設定深度內找到必勝 / 必敗（`W n` / `L n`）時優先採用
- 局面寫在網址中，可直接分享
- 介面語言：日本語 / English / 繁體中文 / 简体中文

## 目錄結構

```
web/         網頁版 (靜態網站)                                → web/README.md
training/    模型蒸餾 pk-distill & pk-train                  → training/README.md
tbgen/       4x4 挑戰局精確解求解器 pk-tbgen (CPU / CUDA)     → tbgen/README.md
tablebase/   3x4 求解表 (內含 clausecker/dobutsu，BSD)        → tablebase/README.md
engine/      C++ 規則引擎、alpha-beta、MCTS、CLI              → engine/README.md
docs/        規則 (rules.md) 、網路編碼 (encoding.md) 、驗證數據 (validation.md) 
```

精確表（4x4 共 14 GiB）放在 [GitHub Release](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1)，不在 git 中。

## 授權

- 程式碼：MIT（[LICENSE](LICENSE)）
- `tablebase/third_party/dobutsu/`：© Robert Clausecker，BSD 2-clause。散布含此程式碼的二進位檔（CLI、Python wheel）或 `dobutsu.tb` 時須附上 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。網頁版不含此程式碼。
