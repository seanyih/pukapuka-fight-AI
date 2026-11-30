# `crossval/`：交叉驗證與基準

規則引擎、3x4 求解表、alpha-beta 的對照檢查。結果見 [docs/validation.md](../docs/validation.md)。

```bash
crossval/run_all.sh build dobutsu.tb
```

| 檔案 | 內容 |
| --- | --- |
| `check_clausecker.cpp` | 規則引擎 vs clausecker/dobutsu（4x3，隨機對局逐局面比對；也在 ctest 中） |
| `ref_js_dump.mjs` + `check_ref_dump.cpp` | 規則引擎 vs 參考工具的 JS（執行時從網路讀取，不收錄原始碼） |
| `compare_dobutsu_cli.py` | 3x4 求解表 vs clausecker 的 `dobutsu` 程式 |
| `bench_search.cpp` | alpha-beta 以求解表為標準答案的準確率 |
| `match_vs_reference.mjs`, `ref_bench.mjs`, `ref_engine.mjs` | 與參考工具對弈 / 同局面比較 |
