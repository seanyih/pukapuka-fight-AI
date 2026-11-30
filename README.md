# pukapuka-fight-AI

**繁體中文** | [English](README.en.md) | [日本語](README.ja.md)

<!-- TODO: 一句話介紹：手遊「ぷかぷかファイト」人機小遊戲（動物將棋型，3x4 / 4x4）的 AI 與精確解 -->

👉 **網頁版：<https://seanyih.github.io/pukapuka-fight-AI/>** <!-- TODO: 確認網址 -->

> ⚠️ 本工具僅供單人任務、人機對戰與自我練習，**請勿用於連線對戰**。

## 本專案的貢獻

<!-- TODO -->
- **精確解**
  - 3x4：完整求解表（與 Tanaka 2009、clausecker/dobutsu 一致，先手 78 手負）
  - 4x4 挑戰局（每方 4 子，子力組 `W2D2T2` / `W2D4`）：自製求解器 `pk-tbgen`（CPU / CUDA），共約 147 億局面
  <!-- 註：4x4 標準 6 子開局「未」被完整求解；寫「已解決遊戲」時請限定範圍 -->
- **AlphaZero 模型**：從精確表蒸餾（`pk-distill`），網頁版直接在瀏覽器推理
- **Alpha-Beta 搜尋**：迭代加深 PVS，用於證明短手數內的必勝 / 必敗
- **蒸餾工具**：任何有精確表的子力組，都能訓練出模仿精確解的網路
- 驗證數據：[docs/validation.md](docs/validation.md)

## 網頁版使用方式

<!-- TODO：截圖 -->
- 對局模式：點棋子 → 點目標格；藍色箭頭 = 我方最佳手，橘色 = 對手
- 擺放模式：自由擺放棋子與持駒，建立任意局面（挑戰關卡）
- AlphaZero 面板：最佳手、局勢、剩餘手數；「確認」直接走出該步
- Alpha-Beta 輔助：在設定深度內找到必勝 / 必敗（`W n` / `L n`）時優先採用
- 局面寫在網址中，可直接分享
- 介面語言：日本語 / English / 繁體中文 / 简体中文

## 目錄結構

```
web/         網頁版（靜態網站，GitHub Pages）                → web/README.md
training/    模型蒸餾 pk-distill（AlphaZero 自我對弈保留）    → training/README.md
tbgen/       4x4 挑戰局精確解求解器 pk-tbgen（CPU / CUDA）   → tbgen/README.md
tablebase/   3x4 求解表（內含 clausecker/dobutsu，BSD）       → tablebase/README.md
engine/      C++ 規則引擎、alpha-beta、MCTS、CLI              → engine/README.md
crossval/    交叉驗證與基準                                   → crossval/README.md
docs/        規則（rules.md）、網路編碼（encoding.md）、驗證數據（validation.md）
```

精確表（4x4 共 14 GiB）放在 [GitHub Release](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1)，不在 git 中。

## 授權

- 程式碼：MIT（[LICENSE](LICENSE)）
- `tablebase/third_party/dobutsu/`：© Robert Clausecker，BSD 2-clause。散布含此程式碼的二進位檔（CLI、Python wheel）或 `dobutsu.tb` 時須附上 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。網頁版不含此程式碼。
- 參考工具（holodori-tools/pukapuka-guide-tool）的原始碼未收錄；交叉驗證腳本在執行時才從網路讀取。
