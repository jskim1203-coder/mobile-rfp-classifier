"""Live demo: paste a SAM.gov notice and see the label the fine-tuned transformer gives it.

Run on a PC (from the project folder):
    uv run --group demo python app/app.py

It also runs on a Hugging Face Space. There, a shared GPU ("ZeroGPU") does the work.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

try:
    import spaces  # only exists on Hugging Face; must be imported before torch
except ImportError:
    spaces = None

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from notice_text import has_keyword, model_text

HERE = Path(__file__).resolve().parent
# On Hugging Face the model sits next to this file; on the PC it is in the models folder.
MODEL_DIR = next(p for p in (HERE / "model", HERE.parent / "models" / "transformer_model") if p.exists())
NO = "NOT_RELEVANT"
MAX_CHARS = 100_000

CUTOFF = json.loads((MODEL_DIR / "cutoff.json").read_text())["cutoff"]
DEVICE = "cuda" if spaces or torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).to(DEVICE).eval()

LABEL_NAMES = {
    "SMARTPHONE": "Smartphone",
    "TABLET": "Tablet",
    "WEARABLE": "Wearable",
    "MOBILE_SERVICE_BUNDLE": "Wireless service with devices",
    NO: "Not relevant",
}


def probabilities(text: str) -> dict[str, float]:
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        p = torch.softmax(model(**inputs).logits[0], dim=0).tolist()
    return {model.config.id2label[i]: v for i, v in enumerate(p)}


if spaces:
    probabilities = spaces.GPU(duration=10)(probabilities)


def classify(title: str, psc: str, desc: str) -> tuple[str, dict[str, float] | None]:
    title, psc, desc = (title or "").strip(), (psc or "").strip(), (desc or "").strip()[:MAX_CHARS]
    if not title and not desc:
        return "Enter a title or a description first.", None
    if not has_keyword(title, desc):
        return ("### Not relevant\nThe text has no mobile-device keyword, such as *phone*, *tablet* or "
                "*wearable*, so the model was not used."), None
    p = probabilities(model_text(title, psc, desc))
    relevant = 1 - p[NO]
    scores = {LABEL_NAMES[k]: v for k, v in p.items()}
    if relevant < CUTOFF:
        return (f"### Not relevant\nRelevance score: **{relevant:.0%}**. "
                f"The model flags a notice at {CUTOFF:.0%} or higher."), scores
    kind = max((k for k in p if k != NO), key=p.get)
    return (f"### Mobile opportunity: {LABEL_NAMES[kind]}\nRelevance score: **{relevant:.0%}**. "
            f"The model flags a notice at {CUTOFF:.0%} or higher."), scores


# Invented examples, not real notices.
EXAMPLES = [
    ["Rugged Tablets for Field Inspectors", "7E21",
     "The agency intends to buy 120 rugged 10-inch tablets with protective cases and a three-year "
     "warranty for use by field inspectors. Quotes are due within 14 days."],
    ["Smartphone Refresh, Regional Office", "7E21",
     "Request for quotations for 85 unlocked 5G smartphones with chargers and screen protectors to "
     "replace devices that no longer receive security updates."],
    ["Ibuprofen 200mg Tablets", "6505",
     "The medical center requires 400 bottles of ibuprofen 200mg tablets, 100 tablets per bottle."],
    ["Respirator Fit Tester with Tablet", "6515",
     "Brand name or equal. Two respirator fit testing systems. Each system includes the tester, a tablet "
     "that runs the software, tubing and an on-site training session."],
]

with gr.Blocks(title="Mobile RFP Classifier") as demo:
    gr.Markdown(
        "# Mobile RFP Classifier\n"
        "Paste a US government contract notice from [SAM.gov](https://sam.gov). A small fine-tuned "
        "transformer decides whether it buys phones, tablets or wearables.\n\n"
        "**It makes mistakes.** On 353 hand-labeled notices it found 68% of the real opportunities, and 74% of "
        "the notices it flagged were real. It is often fooled by medical devices that come with a tablet."
    )
    with gr.Row():
        with gr.Column():
            title = gr.Textbox(label="Title", max_lines=2)
            psc = gr.Textbox(label="Product or service code (optional)", placeholder="7E21", max_lines=1)
            desc = gr.Textbox(label="Description", lines=10, max_lines=20)
            button = gr.Button("Classify", variant="primary")
        with gr.Column():
            verdict = gr.Markdown("The result will appear here.")
            scores = gr.Label(label="Model scores", show_heading=False)
    gr.Examples(EXAMPLES, inputs=[title, psc, desc], label="Examples (invented)")
    gr.Markdown(
        "Use public notices only. This page doesn't save what you paste. "
        "[Code and method](https://github.com/jskim1203-coder/mobile-rfp-classifier). "
        "An independent personal project, not affiliated with any company or government agency."
    )
    button.click(classify, [title, psc, desc], [verdict, scores])

if __name__ == "__main__":
    demo.launch()
