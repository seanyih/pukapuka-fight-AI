# pukapuka-fight-AI

[繁體中文](README.md) | [English](README.en.md) | **日本語**

本リポジトリは、Hololive Dreams のミニゲーム「ぷかぷかファイト」を解析します。このゲームは「どうぶつしょうぎ」の変種です。3 種類の配置の完全解析表と、蒸留によって得られた、ブラウザ上で動く軽量 AI を提供します。

**Web 版：<https://pukapuka-fight.sean9212.workers.dev/ja/>**

> ⚠️ ソロミッション・CPU 戦・自主練習専用です。**オンライン対戦には使用しないでください。**

## 主な成果

### 1. ぷかぷかファイトの強解決（Strongly solved）
1. 3x4：Tanaka 2009 により解決済み。標準の初期配置では先手が 78 手で負け。本リポジトリでは clausecker/dobutsu による独立実装を使用。対称性と組合せインデックスにより 1 局面 1 byte、全体で約 160 MB。
2. 4x4：ゲームに登場するのは各 4 枚のみで、駒構成は `W2D2T2` と `W2D4` の 2 種類。
   1. 独自ソルバー `pk-tbgen`（CPU / CUDA）
   2. 両駒構成の完全解析表を Release で公開。表の構成（対称性による削減、組合せインデックス、1 局面 1 byte）は clausecker の設計を踏襲。展開後はそれぞれ約 13.1 GB / 600 MB、xz 圧縮で約 800 MB / 50 MB。

### 2. 軽量 AI モデル
1. **AlphaZero モデル**：完全解析表から蒸留し、Web 版ではブラウザ上で直接推論します。
2. **Alpha-Beta 探索**：反復深化 PVS。短手数の勝ち・負けの読み切りに使用します。
3. **蒸留ツール**（`pk-distill`）：完全解析表のある駒構成なら、完全解を模倣するネットワークを学習できます。ただし 4x4 で各 4 枚を超えると、解析表のサイズが爆発的に増えます。
4. **AlphaZero 学習**：4x4 で各 4 枚を超える場合は蒸留が使えないため、`pk-train` でモデルを学習できます。3x4 では、同じサイズのモデルが学習によって解析表と 98.8% 一致します（蒸留では 99.8%）。

## Web 版の使い方

![Web 版の画面](docs/images/web-ja.webp)
- 対局モード：駒をクリック → 移動先をクリック；青い矢印 = 自分の最善手、橙 = 相手
- 配置モード：駒と持ち駒を自由に置いて任意の局面を作成
- AlphaZero 欄：最善手・形勢・残り手数；「確定」でその手を指す
- Alpha-Beta 補助：指定した深さ内の勝ち・負けの読み切り（`W n` / `L n`）を優先
- 局面は URL に保存され、そのまま共有可能
- 表示言語：日本語 / English / 繁體中文 / 简体中文

## ディレクトリ構成

```
web/         Web 版（静的サイト）                               → web/README.md
training/    モデル蒸留 pk-distill & pk-train                   → training/README.md
tbgen/       4x4 チャレンジ局ソルバー pk-tbgen（CPU / CUDA）    → tbgen/README.md
tablebase/   3x4 解析表（clausecker/dobutsu 同梱、BSD）          → tablebase/README.md
engine/      C++ ルールエンジン、alpha-beta、MCTS、CLI           → engine/README.md
docs/        ルール（rules.md）、ネットワーク入出力（encoding.md）、検証データ（validation.md）
```

解析表（4x4 合計 14 GiB）は git ではなく [GitHub Releases](https://github.com/seanyih/pukapuka-fight-AI/releases/tag/tables-4x4-v1) で配布しています。

## ライセンス

- コード：MIT（[LICENSE](LICENSE)）
- `tablebase/third_party/dobutsu/`：© Robert Clausecker、BSD 2-clause。これを含むバイナリ（CLI、Python wheel）や `dobutsu.tb` を配布する際は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を同梱してください。Web 版には含まれません。
