# `web/`: web app

A static site; `web/` is the site root (deployable as is), with no build tools or frameworks.

```
index.html, css/, js/       UI (ES modules); js/i18n.js holds the UI strings (ja / en / zh-Hant / zh-Hans)
js/worker.js                analysis Web Workers (one for AlphaZero, one for alpha-beta, running in parallel)
engine/pk_engine.{js,wasm}  WebAssembly engine (prebuilt, committed)
models/4x3.pkn, 4x4.pkn     distilled model weights
assets/pieces/*.svg         piece icons (single colour, coloured with a CSS mask)
wasm/                       the engine's C API, inference code, build script
tools/onnx2pkn.py           ONNX → .pkn converter
tests/check_engine.mjs      Node test
ja/, en/, zh-hant/, zh-hans/  per-language pages, generated from index.html by tools/gen_lang_pages.py
robots.txt, sitemap.xml       crawler hints (sitemap.xml is generated too)
assets/og.jpg               link-preview image (og:image)
```

## Running locally

```bash
python3 -m http.server -d web 8000
```

Open http://localhost:8000/ (the workers and wasm need http; `file://` does not work). The position and moves are stored in the URL (`#p=...&m=...`) and can be shared.

## Language pages and SEO

`index.html` is the root page (shows the saved language) and the template for `ja/`, `en/`, `zh-hant/` and `zh-hans/`, which each have their own title, description and `hreflang` links and always open in their language. The language menu switches between these addresses in place. After editing the `<head>` of `index.html`, the `pageTitle` / `pageDesc` strings in `js/i18n.js`, or the site URL (`SITE` in the script), regenerate the pages and the sitemap:

```bash
python3 web/tools/gen_lang_pages.py
```

## Updating a model

```bash
python3 web/tools/onnx2pkn.py runs/4x4-distill/onnx/best.onnx web/models/4x4.pkn --dump-reference /tmp/ref.json
```

```bash
node web/tests/check_engine.mjs web/models/4x4.pkn /tmp/ref.json
```

The second command checks that the wasm inference matches onnxruntime. Needs `numpy`, `onnx` and `onnxruntime`.

## Rebuilding the engine (needs Emscripten)

```bash
source /path/to/emsdk/emsdk_env.sh && web/wasm/build.sh
```

`engine/src/{core,eval,search,nn,mcts}.cpp` are compiled unchanged, plus:

- `wasm/net.cpp`: a small inference engine (batch 1, float32, WASM SIMD) that runs `.pkn` files without ONNX Runtime.
- `wasm/api.cpp`: the C API (`pk_state`, `pk_mcts_begin` / `pk_mcts_step`, `pk_ab`, `pk_net_load`), returning JSON.
- `wasm/tb_stub.cpp`: the web app has no exact tables; this replaces `Tablebase3x4` (so the wasm contains none of the BSD-licensed dobutsu code).

The UI runs 1,600 (3x4) / 800 (4x4) simulations per position (`SIMS` in `js/main.js`), updating as it goes.
