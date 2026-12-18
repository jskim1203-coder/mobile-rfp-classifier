# Mobile RFP Classifier

> 🚧 **Work in progress.** Results and the live demo will be added as each phase is completed.

Every day, US federal agencies post hundreds of contract opportunities on
[SAM.gov](https://sam.gov). Only a tiny fraction involve mobile devices, yet
missing one can mean missing a deal. This project builds and compares classifiers
that flag **mobile-device opportunities** in the SAM.gov feed and sort them into
categories.

## Task

Each notice gets one label:

| Label | Meaning |
|---|---|
| `SMARTPHONE` | Buys or refreshes mobile phones |
| `TABLET` | Buys tablets (including rugged and 2-in-1) |
| `WEARABLE` | Buys smartwatches, fitness trackers, other body-worn smart devices |
| `MOBILE_SERVICE_BUNDLE` | Wireless service contracts that include devices |
| `NOT_RELEVANT` | Everything else (~99% of notices), including mobile software and services that don't buy devices |

Full definitions and edge-case rules: [docs/labeling_guidelines.md](docs/labeling_guidelines.md).

**Main challenge: extreme class imbalance.** A model that always answers
`NOT_RELEVANT` scores ~99% accuracy but finds zero opportunities. So this project
reports **recall, precision, F1/F2 and PR-AUC**, not accuracy. Recall is
the priority, because a missed opportunity costs more than a false alarm.

## Approach

1. **Data:** public SAM.gov Contract Opportunities bulk data.
2. **Labeling:**
   - weak labels from NAICS/PSC codes and keyword rules
   - LLM-assisted labeling
   - a **human-verified gold test set** reviewed by a domain expert
3. **Three models, compared on the same test set:**
   - **Baseline:** TF-IDF + logistic regression
   - **Fine-tuned transformer** (trained on Google Colab)
   - **LLM** zero-shot / few-shot classification
4. **Evaluation:** per-class metrics, threshold tuning for a recall target,
   error analysis.
5. **Demo:** a Gradio web app; paste a notice and get a label with a confidence score.

## Results

*Coming soon.*

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jskim1203-coder/mobile-rfp-classifier.git
cd mobile-rfp-classifier
uv sync
```

The data is not stored in this repository, because it is too large for GitHub.
Download scripts and step-by-step instructions will be added here.

## Project structure

```
data/raw/            SAM.gov downloads (not committed)
data/processed/      cleaned data and labels (not committed)
docs/                labeling guidelines, notes
notebooks/           exploration and Colab fine-tuning
src/mobile_rfp_classifier/   reusable code
app/                 Gradio demo
results/             metrics and charts
```

## Data and disclaimer

This project uses only **publicly available** data from SAM.gov. It is an
independent personal project and is not affiliated with or endorsed by any
company or government agency.
