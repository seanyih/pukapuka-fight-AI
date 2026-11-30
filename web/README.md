# 網頁版 GUI（`web/`）

靜態網站，`web/` 即網站根目錄（可直接放上 GitHub Pages）。不需要建置工具或框架。

```
index.html, css/, js/       介面（ES modules）
js/worker.js                分析用 Web Worker（AlphaZero 一個、Alpha-Beta 一個，平行執行）
engine/pk_engine.{js,wasm}  WebAssembly 引擎（已建置好、隨 repo 提交）
models/4x3.pkn, 4x4.pkn     網路權重（目前是只訓練 2 次迭代的示範模型）
assets/pieces/*.svg         棋子圖示（單色，以 CSS mask 上色，可直接替換檔案）
wasm/                       引擎的 C API、推理程式、建置腳本
tools/onnx2pkn.py           ONNX → .pkn 轉換
tests/check_engine.mjs      Node 測試
```

## 本機執行

```bash
python3 -m http.server -d web 8000
```

開啟 http://localhost:8000/ 。（Worker 與 wasm 需要 http，不能用 `file://`。）

局面與棋譜會寫在網址的 `#p=...&m=...`，重新整理或分享網址即可還原。

## 引擎（WebAssembly）

`engine/src/{core,eval,search,nn,mcts}.cpp` 原封不動編譯，加上：

- `wasm/net.cpp`：自製的小型推理引擎（batch 1、float32、WASM SIMD），執行 `.pkn` 格式的網路。
  不依賴 ONNX Runtime，同一份程式碼之後也能直接用在原生 / Electron 版。
- `wasm/api.cpp`：C API（`pk_state`、`pk_mcts_begin` / `pk_mcts_step`、`pk_ab`、`pk_net_load`），回傳 JSON。
- `wasm/tb_stub.cpp`：網頁版沒有求解表，取代 `Tablebase3x4`（因此 wasm 內不含 BSD 授權的 dobutsu 程式碼）。

重新建置（需要 Emscripten）：

```bash
source /path/to/emsdk/emsdk_env.sh
```

```bash
web/wasm/build.sh
```

速度參考（Node、單執行緒）：3x4 模型約 1,900 模擬/秒，4x4 約 460 模擬/秒；Alpha-Beta 4x4 深度 12 約 0.5 秒。
介面每個局面跑 1,600（3x4）/ 800（4x4）次模擬，邊算邊更新。

## 換上正式模型

模型端交付的 `best.onnx`（`pukapuka-pvnet-2`）轉成 `.pkn`：

```bash
python3 web/tools/onnx2pkn.py runs/4x3/onnx/best.onnx web/models/4x3.pkn
```

```bash
python3 web/tools/onnx2pkn.py runs/4x4/onnx/best.onnx web/models/4x4.pkn
```

需要 `numpy`、`onnx`。轉換器支援 Conv（含 BatchNorm 摺疊）、Relu、Add、Flatten、Gemm、Softplus、
純量 Mul，也就是 `training/pukapuka_az/model.py` 的架構；改變 blocks / channels 不需要改程式。

驗證轉換結果與 onnxruntime 一致：

```bash
python3 web/tools/onnx2pkn.py runs/4x3/onnx/best.onnx web/models/4x3.pkn --dump-reference /tmp/ref.json
```

```bash
node web/tests/check_engine.mjs web/models/4x3.pkn /tmp/ref.json
```

## 介面行為摘要

- 對局模式：點棋子 → 顯示可走範圍 → 點目標格走棋。藍色箭頭 = 我方最佳手，橘色 = 對手（較細的是預測的下一手）。
- 擺放模式：左右兩側的棋子區選種類後點空格擺放、點持駒區加持駒；點盤上棋子再點空格可移動；紅色 × 刪除；
  上方 `< >` 切換手番。回到對局模式時檢查雙方各有一枚リーダー。
- Alpha-Beta 輔助只在我方手番計算。若在設定深度內證明勝 / 負（`W n` / `L n`，n 為 ply）且與 AlphaZero 的最佳手不同，
  AlphaZero 區塊會被遮住，盤上箭頭改用 Alpha-Beta 的著法。
- 設定（語言、深度、面板開關、棋盤大小）存在 localStorage。
