# `web/`：網頁版

靜態網站，`web/` 即網站根目錄（GitHub Pages 直接部署），不需要建置工具或框架。

```
index.html, css/, js/       介面（ES modules）；js/i18n.js 是介面文字（日 / 英 / 繁中 / 簡中）
js/worker.js                分析用 Web Worker（AlphaZero、Alpha-Beta 各一個，平行執行）
engine/pk_engine.{js,wasm}  WebAssembly 引擎（已建置、隨 repo 提交）
models/4x3.pkn, 4x4.pkn     蒸餾模型權重
assets/pieces/*.svg         棋子圖示（單色，以 CSS mask 上色）
wasm/                       引擎的 C API、推理程式、建置腳本
tools/onnx2pkn.py           ONNX → .pkn 轉換
tests/check_engine.mjs      Node 測試
```

## 本機執行

```bash
python3 -m http.server -d web 8000
```

開啟 http://localhost:8000/ （Worker 與 wasm 需要 http，不能用 `file://`）。局面與棋譜寫在網址的 `#p=...&m=...`，可直接分享。

## 更新模型

```bash
python3 web/tools/onnx2pkn.py runs/4x4-distill/onnx/best.onnx web/models/4x4.pkn --dump-reference /tmp/ref.json
```

```bash
node web/tests/check_engine.mjs web/models/4x4.pkn /tmp/ref.json
```

第二行確認 wasm 推理與 onnxruntime 一致。需要 `numpy`、`onnx`、`onnxruntime`。

## 重新建置引擎（需要 Emscripten）

```bash
source /path/to/emsdk/emsdk_env.sh && web/wasm/build.sh
```

`engine/src/{core,eval,search,nn,mcts}.cpp` 原封不動編譯，加上：

- `wasm/net.cpp`：小型推理引擎（batch 1、float32、WASM SIMD），執行 `.pkn`，不依賴 ONNX Runtime。
- `wasm/api.cpp`：C API（`pk_state`、`pk_mcts_begin` / `pk_mcts_step`、`pk_ab`、`pk_net_load`），回傳 JSON。
- `wasm/tb_stub.cpp`：網頁版不含精確表，取代 `Tablebase3x4`（因此 wasm 內不含 BSD 授權的 dobutsu 程式碼）。

介面每個局面跑 1,600（3x4）/ 800（4x4）次模擬（`js/main.js` 的 `SIMS`），邊算邊更新。
