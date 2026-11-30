export const LANGS = [
  ["ja", "日本語"],
  ["en", "English"],
  ["zh-Hant", "繁體中文"],
  ["zh-Hans", "简体中文"],
];

const S = {
  ja: {
    play: "対局", setup: "配置", reset: "リセット", undo: "一手戻す", github: "GitHub",
    solver: "ソルバー", abAssist: "Alpha-Beta 補助", depth: "補助探索の深さ",
    value: "形勢", plies: "残り手数", confirm: "確定",
    noEnd: "最善手順では {n} 手以内に終わりません",
    noModel: "モデルを読み込めません", loading: "読み込み中",
    selfWins: "自分の勝ち", oppWins: "相手の勝ち", draw: "引き分け",
    needLeaders: "リーダーは両者に 1 枚ずつ必要です",
    panel: "ソルバーを表示 / 隠す",
  },
  en: {
    play: "Play", setup: "Setup", reset: "Reset", undo: "Undo", github: "GitHub",
    solver: "Solver", abAssist: "Alpha-Beta assist", depth: "Assist depth",
    value: "Evaluation", plies: "Plies left", confirm: "Play",
    noEnd: "No forced end within {n} plies",
    noModel: "Model could not be loaded", loading: "Loading",
    selfWins: "You win", oppWins: "Opponent wins", draw: "Draw",
    needLeaders: "Each side needs exactly one Leader",
    panel: "Show / hide solver",
  },
  "zh-Hant": {
    play: "對局", setup: "擺放", reset: "重置", undo: "退回一步", github: "GitHub",
    solver: "求解器", abAssist: "Alpha-Beta 輔助", depth: "輔助求解深度",
    value: "局勢", plies: "剩餘步數", confirm: "確認",
    noEnd: "最佳解法下 {n} 步內不會結束",
    noModel: "無法載入模型", loading: "載入中",
    selfWins: "我方勝", oppWins: "對手勝", draw: "和局",
    needLeaders: "雙方各需要剛好一枚リーダー",
    panel: "顯示 / 隱藏求解器",
  },
  "zh-Hans": {
    play: "对局", setup: "摆放", reset: "重置", undo: "退回一步", github: "GitHub",
    solver: "求解器", abAssist: "Alpha-Beta 辅助", depth: "辅助求解深度",
    value: "局势", plies: "剩余步数", confirm: "确认",
    noEnd: "最佳解法下 {n} 步内不会结束",
    noModel: "无法载入模型", loading: "载入中",
    selfWins: "我方胜", oppWins: "对手胜", draw: "和局",
    needLeaders: "双方各需要刚好一枚リーダー",
    panel: "显示 / 隐藏求解器",
  },
};

let lang = "ja";

export function setLang(l) {
  lang = S[l] ? l : "ja";
  document.documentElement.lang = lang;
}
export function getLang() { return lang; }
export function t(key, vars = {}) {
  const s = S[lang][key] ?? S.ja[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
}
