# Mobile RFP Classifier

Finding the few US government contract notices that buy **mobile devices** among the hundreds of
thousands posted on [SAM.gov](https://sam.gov), and comparing five ways to do it.

**In short**

- Of 603,415 solicitations, only 2,777 (0.5%) even mention a mobile-device keyword, and most of
  those turn out to be something else: pills ("tablets"), spare parts, or a tablet bundled with a
  medical device.
- I labeled 495 notices by hand, giving each a first label before seeing any model's answer: 142 for
  tuning and 353 for the final test of five models.
- **No model wins on everything.** A local LLM (Qwen) finds the most real opportunities: 90% recall.
  A small fine-tuned transformer raises far fewer false alarms: 74% precision against 43%.
- **[Try the live demo](https://huggingface.co/spaces/jskim1203-coder/mobile-rfp-classifier).** It
  shows this week's mobile notices, updated once a day, and scores a notice or a whole SAM.gov file
  in your browser.

## The problem

Government buyers post new mobile-device opportunities on SAM.gov, but they are buried among thousands
of unrelated notices. Missing a real opportunity costs more than reading a false alarm, so this project puts **recall first** and reports F2, which weighs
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

| Model | Recall | Precision | F1 | F2 | Found (of 70) | False alarms | Time per notice |
|---|---|---|---|---|---|---|---|
| **Qwen 3.5 9B**, zero-shot | **90%** (75–100) | 43% (36–50) | 0.58 | **0.74** | **69** | 92 | 31 s, PC without a GPU |
| **Granite 4.2 8B**, zero-shot | 80% (66–93) | 46% (39–54) | 0.59 | 0.70 | 61 | 71 | 4 s, T4 GPU |
| **TF-IDF + logistic regression** | 80% (69–89) | 43% (33–55) | 0.56 | 0.68 | 55 | 63 | 0.0004 s, CPU |
| **DistilBERT**, fine-tuned | 68% (54–82) | **74%** (64–84) | **0.71** | 0.69 | 52 | **18** | 0.004 s, T4 GPU |
| **MiniLM embeddings + logistic regression** | 55% (43–70) | 52% (39–70) | 0.54 | 0.54 | 42 | 26 | 0.02 s, CPU |

Percentages are weighted back to the real mix of notices, so they can differ from the raw counts. Qwen
missed only 1 of 70, but that notice stands for about 7 like it, so its recall is 90%, not 99%.

**What I take from this**

- **The choice depends on the cost of a miss.** To find 69 real notices, Qwen asks a person to read
  161. The transformer finds 52 and asks for only 70.
- **The F2 ranges overlap,** so this test set can't name an overall winner.
- **Fine-tuning mattered.** MiniLM and DistilBERT learned from the same notices, labels and text. MiniLM
  stayed frozen, with only a small classifier trained on top, and on F2 it finished behind even word counts.
  It is also a smaller model, so fine-tuning may not explain the whole gap.
- **Cleaner labels beat more labels.** In tuning, the transformer did better with 139 positive
  examples that both LLMs agreed on than with 233 that Qwen alone had marked.
- **Models repeat their teachers' mistakes.** The transformer's false alarms are mostly medical or
  sensor products with a tablet, and the LLMs that labeled its training data got most of the same ones wrong.

**Why F1 is modest**

- **Real opportunities are rare.** Of the notices that pass the keyword screen and the rules, only
  about 12% are real. Flagging all of them would score an F1 of 0.22.
- **The false alarms are near-misses.** Every notice the models see already mentions a mobile device,
  so they must tell "buys tablets" from "buys a medical device that comes with a tablet".
- **F1 was not the target.** The cutoffs for the three trained models were chosen for F2, which accepts
  more false alarms to miss less.

## How it works

```mermaid
flowchart LR
    A[SAM.gov bulk data<br/>603,415 solicitations] --> B[Keyword screen<br/>2,777 candidates]
    B --> C[Rules reject<br/>706 clear cases]
    C --> D[Two local LLMs<br/>label 2,071]
    D --> E[Weak training labels<br/>FY2024-25]
    D --> F[Human gold set<br/>495 notices]
    E --> G[Train TF-IDF, MiniLM<br/>classifier, DistilBERT]
    F --> H[Tune on 142,<br/>test once on 353]
    G --> H
```

1. **Data.** Amendments and re-posts of one solicitation are merged into one row, and contact columns
   are never loaded.
2. **Weak labels.** Three keyword rules remove clear cases such as drug tablets. Two open-source LLMs,
   running locally with no API fees, label the rest from the written guidelines.
3. **Human gold set.** I work in business development for mobile products in the government sector, so
   I know what these purchases look like. I reviewed 495 notices in a small local web page that hides
   the models' answers until a label is saved. In 10 cases I changed a label after seeing them. Groups where the models said yes or disagreed were sampled more heavily,
   then weighted back to their real size.
4. **Blind recheck.** I labeled 65 notices a second time without seeing my first answer: 35 that looked
   inconsistent and 30 chosen at random. On the random ones, the labels I gave before seeing any
   model's answer matched 26 times (87%).
5. **Training and testing.** Models learn from FY2024–25 and are tested on FY2026 onward. Gold notices
   and copies of them are removed from training. Settings were chosen on a separate tuning set, and
   the transformer's upload file leaves out the test labels, so it could not be tuned on them.
6. **Live demo.** The demo uses the fine-tuned transformer: it raises the fewest false alarms, and at
   135 MB it is small enough to run in a web browser, with no server and no API fees. It was converted
   to ONNX at half precision. An 8-bit version was half the size but changed 4 to 8 test labels, so it
   was not used. In the browser, keyword screen, rules and model gave the same labels as Python on
   every test notice. Once a day a GitHub Actions job downloads SAM.gov's public daily file, scores
   the notices posted in the last 7 days and updates the demo's list.

```mermaid
flowchart LR
    A[SAM.gov daily file] --> B[GitHub Actions<br/>once a day]
    B --> C[Keyword screen,<br/>rules, model]
    C --> D[This week's list<br/>on the demo page]
    E[Visitor's own file<br/>or notice] --> F[Same steps,<br/>in the browser]
```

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
- **The demo misses about 1 in 3 real notices.** It uses the transformer for its size and few false
  alarms, so the page also lists every notice that mentions a mobile device but scored below the cutoff.

## Next steps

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

# 5. MiniLM: embed the notices, tune, then score (uses the file exported in step 4)
uv run --group demo python -m mobile_rfp_classifier.embeddings embed
uv run --group demo python -m mobile_rfp_classifier.embeddings tune
uv run --group demo python -m mobile_rfp_classifier.embeddings test

# 6. Demo: convert the model for the browser, build this week's list, try the page locally
uv run --group demo python -m mobile_rfp_classifier.export_onnx convert
uv run --group demo python -m mobile_rfp_classifier.export_onnx check
uv run --group daily python -m mobile_rfp_classifier.daily --days 7
uv run --group daily python -m mobile_rfp_classifier.site build
uv run --group daily python -m mobile_rfp_classifier.site serve
```

To publish your own copy, create a static Hugging Face Space, sign in with `hf auth login`, and run
`site upload username/space-name`. The [daily workflow](.github/workflows/daily-list.yml) lists
the GitHub variable and secret it needs.

SAM.gov updates its files, so a new download won't match this data exactly.

## Project structure

```
.github/workflows/           daily job that updates the demo's list
data/gold/                   human labels and the sample they came from
docs/                        labeling guidelines
notebooks/                   Colab notebooks (LLM labeling, transformer training)
results/                     benchmark and test scores
src/mobile_rfp_classifier/   all code, including the review page
web/                         demo page that runs the model in the browser
```

Raw data, processed data and trained models are not in the repository because of their size.

## Use of AI

I built this project with an AI coding assistant (Claude). It wrote most of the code and drafted this
page. I set the goal, the labeling rules and the priorities, approved each step, and labeled the gold
set. I discussed some unclear notices with the assistant while labeling; the final labels are mine.

## Data and disclaimer

This project uses only public data from SAM.gov. It is an independent personal project, not
affiliated with or endorsed by any company or government agency.

## License

The code is released under the [MIT License](LICENSE).
