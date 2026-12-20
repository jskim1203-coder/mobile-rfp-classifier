# Mobile RFP Classifier

Finding the few US government contract notices that buy **mobile devices** among the hundreds of
thousands posted on [SAM.gov](https://sam.gov), and comparing four ways to do it.

**In short**

- Of 603,415 solicitations, only 2,777 (0.5%) even mention a mobile-device keyword, and most of
  those turn out to be something else: pills ("tablets"), spare parts, or a tablet bundled with a
  medical device.
- I labeled 495 notices by hand, without seeing any model's answer first, and scored four models on them.
- **No model wins on everything.** A local LLM (Qwen) finds the most real opportunities: 90% recall.
  A small fine-tuned transformer raises far fewer false alarms: 74% precision against 43%.

## The problem

SAM.gov is a good public source for identifying new mobile device contract opportunities. Missing a real opportunity costs
more than reading a false alarm, so this project puts **recall first** and reports F2, which weighs
recall more heavily than precision. Accuracy is not reported: a model that always answers "not
relevant" would be right almost every time and find nothing.

Each notice gets one label:

| Label | Meaning |
|---|---|
| `SMARTPHONE` | Buys or refreshes mobile phones |
| `TABLET` | Buys tablets, including rugged ones and detachable 2-in-1s |
| `WEARABLE` | Buys smartwatches, fitness trackers, smart rings and similar devices |
| `MOBILE_SERVICE_BUNDLE` | Wireless service contracts that include devices |
| `NOT_RELEVANT` | Everything else, including service, software or accessories without devices |

The hard part is judging what a notice actually *buys*. "Respirator fit tester with tablet" is not a
tablet purchase. The rules are in the [labeling guidelines](docs/labeling_guidelines.md).

## Results

Final test set: 353 notices from FY2026 onward, 70 of them real opportunities. Ranges are 95%
bootstrap intervals.

| Model | Recall | Precision | F2 | Found (of 70) | False alarms | Time per notice |
|---|---|---|---|---|---|---|
| **Qwen 3.5 9B**, zero-shot | **90%** (75–100) | 43% (36–50) | **0.74** | **69** | 92 | 31 s, PC without a GPU |
| **Granite 4.2 8B**, zero-shot | 80% (66–93) | 46% (39–54) | 0.70 | 61 | 71 | 4 s, T4 GPU |
| **TF-IDF + logistic regression** | 80% (69–89) | 43% (33–55) | 0.68 | 55 | 63 | 0.0004 s, CPU |
| **DistilBERT**, fine-tuned | 68% (54–82) | **74%** (64–84) | 0.69 | 52 | **18** | 0.004 s, T4 GPU |

Percentages are weighted back to the real mix of notices, so they differ slightly from the raw counts.

**What I take from this**

- **The choice depends on the cost of a miss.** To find 69 real notices, Qwen asks a person to read
  161. The transformer finds 52 and asks for only 70.
- **The F2 ranges overlap,** so this test set can't name an overall winner.
- **Cleaner labels beat more labels.** In tuning, the transformer did better with 139 positive
  examples that both LLMs agreed on than with 233 that Qwen alone had marked.
- **Models repeat their teachers' mistakes.** The transformer's false alarms are mostly medical or
  sensor products with a tablet, and the LLMs that labeled its training data got most of the same ones wrong.

## How it works

```mermaid
flowchart LR
    A[SAM.gov bulk data<br/>603,415 solicitations] --> B[Keyword screen<br/>2,777 candidates]
    B --> C[Rules reject<br/>706 clear cases]
    C --> D[Two local LLMs<br/>label 2,071]
    D --> E[Weak training labels<br/>FY2024-25]
    D --> F[Human gold set<br/>495 notices]
    E --> G[Train TF-IDF<br/>and DistilBERT]
    F --> H[Tune on 142,<br/>test once on 353]
    G --> H
```

1. **Data.** Amendments and re-posts of one solicitation are merged into one row, and contact columns
   are never loaded.
2. **Weak labels.** Three keyword rules remove clear cases such as drug tablets. Two open-source LLMs,
   running locally with no API fees, label the rest from the written guidelines.
3. **Human gold set.** I work in government mobile-device sales, so I know what these purchases look
   like. I reviewed 495 notices in a small local web page that hides the models' answers
   until a label is saved. Groups where the models said yes or disagreed were sampled more heavily,
   then weighted back to their real size.
4. **Blind recheck.** I labeled 65 notices a second time without seeing my first answer: 35 that looked
   inconsistent and 30 chosen at random. On the random ones I gave the same label 28 times (93%).
5. **Training and testing.** Models learn from FY2024–25 and are tested on FY2026 onward. Gold notices
   and copies of them are removed from training. Settings were chosen on a separate tuning set, and
   the transformer's upload file leaves out the test labels, so it could not be tuned on them.

## Limits

- **Small test set.** With 70 real notices, differences of a few points can be luck. Wearables and
  service bundles are too rare to score separately.
- **One reviewer.** The gold labels reflect one person's reading of the guidelines.
- **The recheck may favor the models slightly.** Many of the 35 notices were found by looking at where
  the models and I disagreed. With my first labels only, recall was 82% for Qwen, 72% for Granite and
  64% for DistilBERT.
- **The two sets don't fully agree.** On the smaller tuning set, Granite did better than Qwen.
- **The keyword screen can miss notices.** None of the 92 notices I checked without a keyword was
  relevant, but that sample is too small to prove that nothing is missed.
- **Text only.** Attachments, where details often are, were not read.

## Next steps

- A live demo: paste a notice and see the predicted label.
- A commercial LLM scored on the same gold set, with its cost.
- "Partner opportunities", where a mobile device is one component of a larger system.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and about 5 GB of disk space for the data. Labeling also
needs [Ollama](https://ollama.com) and takes many hours on a CPU;
[this notebook](notebooks/colab_llm_label.ipynb) does it on a free Colab GPU.

```bash
git clone https://github.com/jskim1203-coder/mobile-rfp-classifier.git
cd mobile-rfp-classifier
uv sync

# 1. Download and clean the public data
uv run python -m mobile_rfp_classifier.download current FY2024 FY2025 FY2026
uv run python -m mobile_rfp_classifier.build_dataset clean
uv run python -m mobile_rfp_classifier.build_dataset sample --negatives 20000

# 2. Weak labels: rules, then two local LLMs
uv run python -m mobile_rfp_classifier.labeling_rules --save
uv run python -m mobile_rfp_classifier.llm_label run --models qwen3.5:9b granite4.2:8b

# 3. TF-IDF: tune, then score on the test set
uv run python -m mobile_rfp_classifier.baseline tune
uv run python -m mobile_rfp_classifier.baseline test

# 4. Transformer: export, train in notebooks/colab_train_transformer.ipynb, then score
uv run python -m mobile_rfp_classifier.transformer export
uv run python -m mobile_rfp_classifier.transformer score
```

SAM.gov updates its files, so a new download won't match this data exactly.

## Project structure

```
data/gold/                   human labels and the sample they came from
docs/                        labeling guidelines
notebooks/                   Colab notebooks (LLM labeling, transformer training)
results/                     benchmark and test scores
src/mobile_rfp_classifier/   all code, including the review page
```

Raw data, processed data and trained models are not in the repository because of their size.

## Use of AI

I built this project with an AI coding assistant (Claude). It wrote most of the code and drafted this
page. I set the goal, the labeling rules and the priorities, approved each step, and labeled the gold
set. I discussed some unclear notices with the assistant while labeling; the final labels are mine.

## Data and disclaimer

This project uses only public data from SAM.gov. It is an independent personal project, not
affiliated with or endorsed by any company or government agency.
