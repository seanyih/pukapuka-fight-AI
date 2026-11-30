# pukapuka-fight-AI

[繁體中文](README.md) | [English](README.en.md) | **日本語**

<!-- TODO: 一行紹介：スマホゲーム「ぷかぷかファイト」の CPU 戦ミニゲーム（どうぶつしょうぎ型、3x4 / 4x4）の AI と完全解析 -->

👉 **Web 版：<https://seanyih.github.io/pukapuka-fight-AI/>** <!-- TODO: URL 確認 -->

> ⚠️ ソロミッション・CPU 戦・自主練習専用です。**オンライン対戦には使用しないでください。**

## 本プロジェクトの成果

<!-- TODO -->
- **完全解析**
  - 3x4：全局面の解析表（Tanaka 2009・clausecker/dobutsu と一致、先手 78 手負け）
  - 4x4 チャレンジ局（各 4 枚、駒構成 `W2D2T2` / `W2D4`）：独自ソルバー `pk-tbgen`（CPU / CUDA）、約 147 億局面
  <!-- 注：4x4 の標準 6 枚初期配置は完全解析されていない。「解決済みゲーム」の範囲を明記すること -->
- **AlphaZero モデル**：解析表から蒸留（`pk-distill`）、ブラウザ上で推論
- **Alpha-Beta 探索**：反復深化 PVS、短手数の勝ち・負けを読み切り
- **蒸留ツール**：解析表のある駒構成なら、完全解を模倣するネットワークを学習可能
- 検証データ：[docs/validation.md](docs/validation.md)（中国語）

## Web 版の使い方

<!-- TODO：スクリーンショット -->
- 対局モード：駒をクリック → 移動先をクリック；青い矢印 = 自分の最善手、橙 = 相手
- 配置モード：駒と持ち駒を自由に置いて任意の局面（チャレンジステージ）を作成
- AlphaZero 欄：最善手・形勢・残り手数；「確定」でその手を指す
- Alpha-Beta 補助：指定した深さ内の勝ち・負けの読み切り（`W n` / `L n`）を優先
- 局面は URL に保存され、そのまま共有可能
- 表示言語：日本語 / English / 繁體中文 / 简体中文

## ディレクトリ構成

```
web/         Web 版（静的サイト、GitHub Pages）                  → web/README.md
training/    蒸留 pk-distill（AlphaZero 自己対局は保持）         → training/README.md
tbgen/       4x4 チャレンジ局ソルバー pk-tbgen（CPU / CUDA）     → tbgen/README.md
tablebase/   3x4 解析表（clausecker/dobutsu 同梱、BSD）           → tablebase/README.md
engine/      C++ ルールエンジン、alpha-beta、MCTS、CLI            → engine/README.md
crossval/    クロス検証とベンチマーク                             → crossval/README.md
docs/        rules.md、encoding.md（ネットワーク入出力）、validation.md
```

解析表（4x4 合計 14 GiB）は git ではなく [GitHub Releases](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1) で配布しています。
各ディレクトリの README とドキュメントは中国語です。

## ライセンス

- コード：MIT（[LICENSE](LICENSE)）
- `tablebase/third_party/dobutsu/`：© Robert Clausecker、BSD 2-clause。これを含むバイナリ（CLI、Python wheel）や `dobutsu.tb` を配布する際は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を同梱してください。Web 版には含まれません。
- 参考ツール（holodori-tools/pukapuka-guide-tool）のソースは含まれていません。クロス検証スクリプトは実行時に取得します。
