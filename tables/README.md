# 已求解的精確表

表檔很大，**不放在 git 裡**，請從 GitHub Release 下載：
<https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1>

| 檔案 | 內容 | 下載大小 | 解壓後 |
| --- | --- | --- | --- |
| `4x4_W2D4.pktb.xz` | 4x4 子力組 B：クジラ 2、イルカ 4 + 兩隻リーダー（`W..d/L..d/D..l/D..w` 挑戰局，理論上和棋） | 52 MB | 661,653,128 bytes（631 MiB） |
| `4x4_W2D2T2.pktb.xz` | 4x4 子力組 A：クジラ 2、イルカ 2、カメ 2 + 兩隻リーダー | 825 MB | 14,094,121,448 bytes（13.1 GiB） |

## 下載與解壓

1. 到上面的 Release 頁面，下載想要的 `.pktb.xz`，放進 `tables/`。
   （`.sha256` 已在 repo 裡；也可以用 `gh release download tables-4x4-v1 -D tables -p "*.xz"`。）
2. 解壓。解壓後需要足夠的磁碟空間（W2D2T2 要 14 GB）。

```bash
# 方法 A：xz（Linux / macOS / WSL；Windows 可用 7-Zip 或 Git Bash 的 xz）
xz -dk tables/4x4_W2D4.pktb.xz
xz -dk tables/4x4_W2D2T2.pktb.xz
(cd tables && sha256sum -c 4x4_W2D4.sha256 4x4_W2D2T2.sha256)   # macOS: shasum -a 256 -c

# 方法 B：只需要 Python 標準函式庫，Windows / macOS / Linux 都可以，會自動用 .sha256 驗證
python tables/unpack.py tables/4x4_W2D4.pktb.xz
python tables/unpack.py tables/4x4_W2D2T2.pktb.xz
```

方法 B 解壓 13 GB 的表在純 Python 下很慢（數十分鐘），有 `xz` 的話建議用方法 A。

之後就能使用：

- `build/pukapuka analyze --pos "4x4 W..d/L..d/D..l/D..w - S" --tb tables/4x4_W2D4.pktb`
- `core.load_exact_table("tables/4x4_W2D4.pktb")`
- `pk-distill --tb tables/4x4_W2D4.pktb,tables/4x4_W2D2T2.pktb,...`

`.pktb` / `.pktb.xz` 已列在 `.gitignore`，放在 `tables/` 不會被 git 追蹤。

## 來源與驗證

- 由 `pk-tbgen --board 4x4 --material W2D4`（或 `W2D2T2`）產生（本專案的求解器，MIT 授權，不含 clausecker 的程式碼）。
  - W2D4：4 執行緒 554 秒，67 輪，最長 133 手；隨機抽查 200,000 局面 Bellman 一致性：0 不一致。
- 想自行重算或檢查：

```bash
build/pk-tbgen --board 4x4 --material W2D4 --load tables/4x4_W2D4.pktb --verify 1000000
```

## 自己壓縮／發佈新的大表

```bash
xz -6e -T0 -k big.pktb
sha256sum big.pktb > big.sha256
gh release create <tag> big.pktb.xz big.sha256 tables/unpack.py
```

GitHub Release 單檔上限 2 GB；超過的話用 `python tables/unpack.py --split big.pktb.xz --part-mb 1900` 切塊，
使用者把 `.part000`、`.part001`、… 放在同一資料夾後，執行 `python tables/unpack.py tables/big.pktb.xz.part000`
即可自動接回、解壓並驗證。
