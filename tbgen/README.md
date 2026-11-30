# `tbgen/`：4x4 挑戰局精確解（`pk-tbgen`）

對「固定子力組成」的所有局面做後退解析（retrograde analysis），得到每個局面的精確勝 / 和 / 負與到終局的手數。
CPU（OpenMP）與 GPU（CUDA）共用同一份程式碼。

## 已解出的表

棋子不會離場（被吃 → 持駒），同一盤棋從頭到尾都屬於同一組子力。

| 子力組 | 內容（雙方合計，另有兩隻リーダー） | 局面數 | 表檔 |
| --- | --- | --- | --- |
| A `W2D2T2` | クジラ 2、イルカ 2、カメ 2（含金カメ） | 14,094,121,320 | 13.1 GiB（xz 825 MB） |
| B `W2D4` | クジラ 2、イルカ 4 | 661,653,000 | 0.62 GiB（xz 52 MB） |

表放在 GitHub Release（不在 git 裡）：<https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1>

```bash
gh release download tables-4x4-v1 -D tables
```

```bash
cd tables && xz -dk *.pktb.xz && sha256sum -c *.sha256
```

沒有 `xz` 的話（例如 Windows）：`python unpack.py 4x4_W2D4.pktb.xz`（Release 內附，只需標準函式庫，會自動驗證 sha256）。

讀表會把整個檔案讀進 RAM（A 需要 13.1 GiB）。

## 建置

CPU 版隨主專案一起建置（`build/pk-tbgen`）。GPU 版：裝 CUDA Toolkit 後重新 configure，
看到 `pukapuka: CUDA found ..., GPU solver enabled` 即可。WSL2 + Ubuntu 套件版 CUDA 12.0 需指定 g++-12：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_HOST_COMPILER=g++-12
```

```bash
cmake --build build -j --target pk-tbgen
```

## 重新求解 / 驗證

```bash
build/pk-tbgen --board 4x4 --material W2D2T2 --out 4x4_W2D2T2.pktb --gpu --verify 1000000
```

```bash
build/pk-tbgen --board 4x4 --material W2D4 --load tables/4x4_W2D4.pktb --verify 1000000
```

不用 GPU 時拿掉 `--gpu`；`--estimate` 只印出記憶體 / 大小估計。

## 使用

- 蒸餾：`pk-distill --tb tables/4x4_W2D2T2.pktb,tables/4x4_W2D4.pktb ...`（見 [training/README.md](../training/README.md)）
- Python：`core.load_exact_table("tables/4x4_W2D4.pktb")`，介面同 3x4 的 `core.Tablebase`（`covers` / `probe` / `analyze`）。
- CLI：`build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb`

## 原理與檔案格式

- 只存「輪到走的一方 = 先手」的局面（後手走的局面旋轉 180° 並交換顏色）；列數為偶數時再用上下鏡射，表減半。
- 索引 = リーダー配置 × 持駒組合（cohort）× 各種棋子所佔格子的組合編號 × 每顆棋子的歸屬（カメ另加是否升變），一一對應、無浪費。
- 第 r 輪先標「有一手讓對方必敗 → 2r−1 手內勝」，再標「每一手都讓對方必勝 → 2r 手後負」；沒有新結果時其餘為和。
  三次重複判和規則下，勝負與手數不變。
- `*.pktb` = 128 byte 標頭（盤面、子力、規則、局面數）+ 每局面 1 byte：`e > 0` 勝（2e−1 手）、`e < 0` 負（−2e 手）、`0` 和。
- 規則與主引擎完全相同（`TryRule::LeaderMove`）；無合法手記為「2 手後負」（同 clausecker 慣例）。

驗證結果見 [docs/validation.md](../docs/validation.md)。
