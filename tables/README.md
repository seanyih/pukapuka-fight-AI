# 已求解的精確表

| 檔案 | 內容 | 壓縮 | 解壓後 |
| --- | --- | --- | --- |
| `4x4_W2D4.pktb.xz` | 4x4 子力組 B：クジラ 2、イルカ 4 + 兩隻リーダー（`W..d/L..d/D..l/D..w` 挑戰局，理論上和棋） | 52.2 MB（xz -6e，原始大小的 7.9%） | 661,653,128 bytes |

解壓（只需要 Python 標準函式庫，Windows / macOS / Linux 都可以；會用 `.sha256` 驗證）：

```bash
python tables/unpack.py tables/4x4_W2D4.pktb.xz
```

也可以用 `xz -dk tables/4x4_W2D4.pktb.xz`。之後就能使用：

- `build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb`
- `core.load_exact_table("tables/4x4_W2D4.pktb")`
- `pk-distill --tb tables/4x4_W2D4.pktb,...`

## 來源與驗證

- 由 `pk-tbgen --board 4x4 --material W2D4` 產生（本專案的求解器，MIT 授權，不含 clausecker 的程式碼）。
  - 4 執行緒 554 秒，67 輪，最長 133 手。
  - 隨機抽查 200,000 局面 Bellman 一致性：0 不一致。
- 想自行重算或檢查：

```bash
build/pk-tbgen --board 4x4 --material W2D4 --load tables/4x4_W2D4.pktb --verify 1000000
```

## 很大的表（例如子力組 A，13 GB）

GitHub 單檔上限是 100 MB，大表要先壓縮再切塊：

```bash
xz -6e -T0 -k 4x4_W2D2T2.pktb
```

```bash
python tables/unpack.py --split 4x4_W2D2T2.pktb.xz --part-mb 95
```

使用時把 `.part000`、`.part001`、… 放在同一個資料夾，再執行：

```bash
python tables/unpack.py tables/4x4_W2D2T2.pktb.xz.part000
```

它會自動接回所有片段、解壓並驗證。子力組 A 壓縮後大約 1 GB（估計），放進 git 會讓 repo 永久變大，
可以考慮改放 GitHub Release 的附件（單檔上限 2 GB）。
