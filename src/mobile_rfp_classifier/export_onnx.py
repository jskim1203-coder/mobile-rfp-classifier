"""Convert the trained transformer to ONNX so it can run in a web browser, and check its answers.

Usage (from the project folder):
    uv run --group demo python -m mobile_rfp_classifier.export_onnx convert
    uv run --group demo python -m mobile_rfp_classifier.export_onnx check

`convert` writes models/web/mobile-rfp/ in the layout Transformers.js expects:
    config.json, tokenizer.json, tokenizer_config.json, cutoff.json
    onnx/model.onnx            full precision (32-bit numbers)
    onnx/model_fp16.onnx       half precision (16-bit numbers), half the size

`check` runs both files on every test notice the model scored and compares them with the
probabilities from Colab. A smaller file may be used only if no label changes.
8-bit compression (onnxruntime quantize_dynamic) was tried too, and changed 4 to 8 test labels.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from mobile_rfp_classifier.llm_label import NOTICES_PATH, PROJECT_ROOT
from mobile_rfp_classifier.transformer import PREDICTIONS_PATH, short_text

MODEL_DIR = PROJECT_ROOT / "models" / "transformer_model"
WEB_DIR = PROJECT_ROOT / "models" / "web" / "mobile-rfp"
FULL, SMALL = WEB_DIR / "onnx" / "model.onnx", WEB_DIR / "onnx" / "model_fp16.onnx"
NO = "NOT_RELEVANT"


def remove_notes(model):
    """Delete the exporter's debugging notes: they hold folder paths from the PC that ran it."""
    def clean(graph):
        for x in [graph, *graph.node, *graph.initializer, *graph.input, *graph.output, *graph.value_info]:
            x.ClearField("doc_string")
            x.ClearField("metadata_props")
        for node in graph.node:
            for a in node.attribute:
                if a.HasField("g"):
                    clean(a.g)

    clean(model.graph)
    for x in [model, *model.functions, *(n for f in model.functions for n in f.node)]:
        x.ClearField("doc_string")
        x.ClearField("metadata_props")
    if str(PROJECT_ROOT.parent).encode() in model.SerializeToString():
        raise SystemExit("The model still holds a folder path from this PC. Don't publish it.")
    return model


def convert() -> None:
    import onnx
    import torch
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    FULL.parent.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "cutoff.json"):
        shutil.copy2(MODEL_DIR / name, WEB_DIR / name)

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    sample = tokenizer(["a short example", "a second, slightly longer example text"],
                       padding=True, return_tensors="pt")
    batch, length = torch.export.Dim("batch"), torch.export.Dim("sequence", max=512)
    torch.onnx.export(
        Logits(model), (sample["input_ids"], sample["attention_mask"]), FULL,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: length}, "attention_mask": {0: batch, 1: length}},
        dynamo=True, external_data=False,
    )
    # Inputs and outputs stay 32-bit, so the web page passes the same numbers to either file.
    full = remove_notes(onnx.load(FULL))
    onnx.save(full, FULL)
    onnx.save(remove_notes(convert_float_to_float16(full, keep_io_types=True)), SMALL)
    for f in (FULL, SMALL):
        print(f"{f.relative_to(PROJECT_ROOT)}: {f.stat().st_size / 1e6:.0f} MB")


def check() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    result = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    cutoff = json.loads((WEB_DIR / "cutoff.json").read_text())["cutoff"]
    labels = [json.loads((WEB_DIR / "config.json").read_text())["id2label"][str(i)] for i in range(5)]
    notices = pd.read_parquet(NOTICES_PATH, columns=["sol_key", "Title", "ClassificationCode", "Description"])
    notices = notices.set_index("sol_key")
    tok = Tokenizer.from_file(str(WEB_DIR / "tokenizer.json"))
    tok.enable_truncation(512)

    def label(p: dict) -> str:
        return NO if 1 - p[NO] < cutoff else max((k for k in p if k != NO), key=p.get)

    for path in (FULL, SMALL):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        gaps, flips, near, started = [], [], 0, time.time()
        for row in result["test"]:
            n = notices.loc[row["sol_key"]]
            enc = tok.encode(short_text(n["Title"], n["ClassificationCode"], n["Description"]))
            ids = np.array([enc.ids], dtype=np.int64)
            logits = session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0].astype(float)
            e = np.exp(logits - logits.max())
            mine = dict(zip(labels, (e / e.sum()).tolist()))
            colab = row["probabilities"]
            gaps.append(abs((1 - mine[NO]) - (1 - colab[NO])))
            near += abs((1 - colab[NO]) - cutoff) < 0.05
            if label(mine) != label(colab):
                flips.append((row["sol_key"], label(colab), label(mine), round(1 - mine[NO], 3)))
        print(f"\n{path.name} ({path.stat().st_size / 1e6:.0f} MB), {len(gaps)} test notices, "
              f"{(time.time() - started) / len(gaps) * 1000:.0f} ms each")
        print(f"  relevance score gap vs Colab: largest {max(gaps):.4f}, average {np.mean(gaps):.5f}")
        print(f"  notices within 5 points of the cutoff: {near}")
        print(f"  label changes: {len(flips)} {flips}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["convert", "check"])
    {"convert": convert, "check": check}[p.parse_args().step]()


if __name__ == "__main__":
    main()
