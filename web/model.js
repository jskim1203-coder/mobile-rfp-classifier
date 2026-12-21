// Loads the fine-tuned model in the browser and scores one notice at a time.
// Everything runs on the visitor's computer: notices are never sent to a server.

import { AutoModelForSequenceClassification, AutoTokenizer, Tensor, env } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { modelText } from "./textprep.js";

env.allowRemoteModels = false; // load only the files served next to this page
env.allowLocalModels = true;
// A path, not a full web address: the library checks local files only for paths.
env.localModelPath = new URL("./models/", import.meta.url).pathname;

export const NO = "NOT_RELEVANT";
const MODEL = "mobile-rfp";
let loaded = null;

/** Load once; later calls reuse it. Half precision passed the same test as full precision. */
export function loadModel() {
  loaded ??= (async () => {
    const [tokenizer, model, cutoff] = await Promise.all([
      AutoTokenizer.from_pretrained(MODEL),
      AutoModelForSequenceClassification.from_pretrained(MODEL, { dtype: "fp16", device: "wasm" }),
      fetch(new URL(`./models/${MODEL}/cutoff.json`, import.meta.url)).then(r => r.json()),
    ]);
    return { tokenizer, model, cutoff: cutoff.cutoff };
  })();
  loaded.catch(() => { loaded = null; }); // allow a retry after a failed download
  return loaded;
}

function softmax(values) {
  const top = Math.max(...values);
  const e = values.map(v => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / sum);
}

const MAX_TOKENS = 512;

/**
 * Token ids, cut to 512 the way Python does it: keep the end-of-text marker ([SEP]) as the last token.
 * (Transformers.js drops it when it shortens a text, which changed the answer for very long notices.)
 */
export async function encode(text) {
  const { tokenizer } = await loadModel();
  const ids = Array.from(tokenizer(text).input_ids.data, Number);
  return ids.length <= MAX_TOKENS ? ids : [...ids.slice(0, MAX_TOKENS - 1), tokenizer.sep_token_id];
}

/** Probabilities for each label, from text already prepared by modelText. */
export async function probabilities(text) {
  const { model } = await loadModel();
  const ids = await encode(text);
  const shape = [1, ids.length];
  const inputs = {
    input_ids: new Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
  };
  const { logits } = await model(inputs);
  const p = softmax(Array.from(logits.data, Number));
  return Object.fromEntries(p.map((v, i) => [model.config.id2label[i], v]));
}

/** Verdict for one notice: relevance score, most likely device, and whether it is flagged. */
export async function scoreNotice(title, psc, desc) {
  const { cutoff } = await loadModel();
  const p = await probabilities(modelText(title, psc, desc));
  const relevance = 1 - p[NO];
  const device = Object.keys(p).filter(k => k !== NO).reduce((a, b) => (p[a] >= p[b] ? a : b));
  return { probabilities: p, relevance, device, flagged: relevance >= cutoff, cutoff };
}
