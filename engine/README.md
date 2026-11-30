# `engine/`：C++ 規則引擎

規則、評價函數、alpha-beta、神經網路編碼、批次 MCTS。訓練套件（`training/`）與網頁版（`web/wasm/`）都直接編譯這裡的程式碼。

| 檔案 | 內容 |
| --- | --- |
| `core` | 棋盤、走法生成、勝負判定（規則見 [docs/rules.md](../docs/rules.md)） |
| `search`, `eval` | 迭代加深 PVS + 置換表 + 靜態搜尋 + MultiPV |
| `nn` | 網路輸入 / 輸出編碼（見 [docs/encoding.md](../docs/encoding.md)） |
| `mcts` | 批次 MCTS（訓練與網頁版共用） |
| `tools/cli.cpp` | 命令列工具 `pukapuka`（精確表查詢 + alpha-beta） |

## 建置與測試

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

```bash
ctest --test-dir build
```

## CLI

```bash
build/pukapuka analyze --start 4x3 --tb dobutsu.tb
```

```bash
build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb
```

沒有表覆蓋的局面自動退回 alpha-beta（標示 approximate）。`L78` = 最佳應對下 78 手後輸，`W13` = 13 手內必勝，`D` = 和。
