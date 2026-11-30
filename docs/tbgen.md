# pk-tbgen：小子力 4x4 挑戰局的精確解（求解器）

`pk-tbgen` 會對「固定子力組成」的所有局面做後退解析（retrograde analysis）。
結果是每個局面的精確勝 / 和 / 負，以及到終局的手數。CPU（OpenMP）與 GPU（CUDA）共用同一份程式碼。

## 1. 已知的挑戰局子力

棋子永遠不會離場（被吃 → 持駒），所以同一盤棋從頭到尾都屬於同一組子力：

| 子力組 | 內容（雙方合計，另有兩隻リーダー） | 已記錄的開局 |
| --- | --- | --- |
| **A：`W2D2T2`** | クジラ 2、イルカ 2、カメ 2（含金カメ） | `4x4 ..t./Lt../W.l./d..w D S`、`4x4 L.../.W../...w/..lt DTd S`、`4x4 ..T./Lw../.d.D/W.lt - S` |
| **B：`W2D4`** | クジラ 2、イルカ 4 | `4x4 W..d/L..d/D..l/D..w - S`（理論上和棋） |

## 2. 大小、記憶體、時間

| 子力組 | 局面數 | GPU 求解 | CPU 求解 | 表檔 |
| --- | --- | --- | --- | --- |
| A `W2D2T2` | 14,094,121,320 | 4.9 GiB VRAM + 13.1 GiB RAM | 14.7 GiB RAM | **13.1 GiB** |
| B `W2D4` | 661,653,000 | 0.23 GiB VRAM + 0.62 GiB RAM | 0.69 GiB RAM | **0.62 GiB** |

`pk-tbgen --board 4x4 --material W2D2T2 --estimate` 會印出這些數字，不做計算。

**時間**：

- 子力組 B 在本開發環境（4 vCPU Xeon 2.3 GHz）**實測 554 秒**：67 輪，最長的勝負 133 手。
- 實測每個局面的計算成本，兩組子力差不多。子力組 A 的局面數是 B 的 21.3 倍，所以估計：

| 機器 | 子力組 A | 子力組 B |
| --- | --- | --- |
| 本開發環境 4 vCPU | 約 4–5 小時 | 9 分鐘（實測） |
| 使用者 PC，CPU（20+ 執行緒） | 約 30–60 分鐘（估計） | 1–2 分鐘（估計） |
| 使用者 PC，RTX 4070 Ti | 約 5–15 分鐘（**估計，未實測**：這裡沒有 GPU） | < 1 分鐘（估計） |

## 3. 建置

CPU 版不需要額外依賴（`cmake --build build` 就會產生 `build/pk-tbgen`）。

GPU 版：安裝 CUDA Toolkit 後重新 configure，看到 `pukapuka: CUDA found ..., GPU solver enabled` 即可。

- **WSL2（建議）**：Windows 端的 NVIDIA 驅動已支援 WSL。Ubuntu 內：

```bash
sudo apt install -y nvidia-cuda-toolkit g++-12
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_HOST_COMPILER=g++-12
```

```bash
cmake --build build -j --target pk-tbgen
```

  （Ubuntu 套件的 CUDA 12.0 只支援到 g++-12，所以要指定 host compiler。
  若安裝的是 NVIDIA 官方 apt 源的新版 CUDA，可以省略這個參數。）
- **原生 Windows**：Visual Studio 2022 + CUDA Toolkit 12.x，同樣的 `cmake` 指令。
- 架構預設編譯 RTX 40 / 30 / 20 系列（sm_89 / 86 / 75）。其他 GPU 加 `-DCMAKE_CUDA_ARCHITECTURES=..`。

## 4. 執行

**第一次用 GPU 版時，請先用子力組 B 確認 GPU 與 CPU 的結果逐位元相同**（GPU 程式碼在開發環境只編譯過、沒跑過）：

```bash
build/pk-tbgen --board 4x4 --material W2D4 --out 4x4_W2D4.pktb
```

```bash
build/pk-tbgen --board 4x4 --material W2D4 --out 4x4_W2D4_gpu.pktb --gpu
```

```bash
cmp 4x4_W2D4.pktb 4x4_W2D4_gpu.pktb && echo identical
```

（Windows：`fc /b 4x4_W2D4.pktb 4x4_W2D4_gpu.pktb`）

接著算子力組 A。`--verify` 會在算完後，用主規則引擎隨機抽查一百萬個局面的一致性（也可以事後對已存在的表執行：`--load 檔案 --verify N`）：

```bash
build/pk-tbgen --board 4x4 --material W2D2T2 --out 4x4_W2D2T2.pktb --gpu --verify 1000000
```

不用 GPU 時拿掉 `--gpu`（`--threads N` 指定執行緒數，預設全部）。過程中每一「輪」印一行進度，
例如 `round  12 win : 1234567 new (95 s)`。

## 5. 使用結果

已求解並放在 repo 裡的表：`tables/`（子力組 B，xz 壓縮 52 MB），用 `python tables/unpack.py` 解壓。


- CLI：`build/pukapuka analyze --pos "<局面>" --tb dobutsu.tb,4x4_W2D2T2.pktb,4x4_W2D4.pktb`
  - 有表覆蓋的局面會顯示 `tablebase (exact)`，其他局面退回 alpha-beta。
- Python：`core.load_exact_table("4x4_W2D2T2.pktb")`（或 `core.GenericTablebase(path)`），
  介面與 3x4 的 `core.Tablebase` 相同：`covers`、`probe`、`analyze`。
- C++：`pk::GenericTablebase`（`tbgen/include/pukapuka/tbgen_io.hpp`）。它與 `Tablebase3x4` 都實作
  `pk::ExactOracle` 介面，見 `docs/ENGINE_API.md`。
- **讀表會把整個檔案讀進 RAM**（子力組 A 要 13.1 GiB）。蒸餾和 PC 分析在使用者的 64 GB 機器上沒問題；
  若要隨 PC 版散布，之後可以改成 mmap 或壓縮。
- 蒸餾（訓練網路模仿精確解）見 `training/README.md` 的 `pk-distill` 一節：

```bash
pk-distill --tb 4x4_W2D2T2.pktb,4x4_W2D4.pktb --config training/configs/4x4.toml --out runs/4x4-distill
```

## 6. 原理與檔案格式

- 只存「先手（輪到走的一方）走」的局面。後手走的局面旋轉 180° 並交換顏色。
  列數為偶數時再用上下鏡射：先手リーダー一定在上半盤，表的大小減半。
- 索引 = リーダー配置 ×（每種棋子在雙方持駒中的數量組合 → cohort）× 每種棋子所佔格子的組合編號 ×
  每顆棋子的歸屬（カメ另加是否升變）。這是一一對應，沒有浪費的格子。
- 演算法：第 r 輪先標「有一手能讓對方必敗 → 2r−1 手內勝」，再標「每一手都讓對方必勝 → 2r 手後負」。
  沒有新結果時，剩下的就是和棋（雙方都無法強制獲勝；本遊戲的三次重複判和規則下，勝負與手數不變）。
- GPU：每個 thread 處理 32 個局面。在 GPU 上解碼局面、產生所有走法、計算每個子局面的索引、
  讀它的 2-bit 狀態。表格資料（約 20 KB）放在 shared memory。
- 檔案 `*.pktb` = 128 byte 標頭（盤面、子力、規則、局面數）+ 每局面 1 byte：
  `e > 0` 勝（2e−1 手）、`e < 0` 負（−2e 手）、`0` 和。
- 超過 127 輪時，手數會停在 253 手，勝 / 和 / 負仍然精確（目前已知的子力組都遠低於這個數）。
- 規則與主引擎完全相同（`TryRule::LeaderMove`）。沒有合法手的局面記為「2 手後負」，與 clausecker 的慣例相同。

## 7. 驗證

- `build/test_tbgen`（ctest 的一部分）：
  - 子力組 A、B 與 3x4 標準子力各隨機抽 20,000 個局面：
    - 索引 ↔ 局面互為反函數；
    - 立即勝判定、所有子局面集合與主規則引擎（`pk::Position`）完全一致。
  - 7 種小子力（含カメ升變、相同棋子、3x3 / 4x3 / 3x4 / 4x4 盤），把整張表算完，
    與「只用主規則引擎建圖」的獨立求解器逐局面比對：0 差異。
- 子力組 B 的實際求解：抽查 200,000 局面，0 不一致。
- 3x4 標準子力用 pk-tbgen 從頭求解（4 執行緒 13 分鐘，87 輪），與 clausecker 的表逐局面比對：
  **1,495,575,173 局面 0 差異**（含手數）。
