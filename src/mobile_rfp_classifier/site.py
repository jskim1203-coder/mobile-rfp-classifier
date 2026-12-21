"""Build, test and publish the web page that runs the model in the visitor's browser.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.site build         # put the page together in build/site
    uv run python -m mobile_rfp_classifier.site check-data    # add test cases for web/check.html
    uv run python -m mobile_rfp_classifier.site serve         # open it at http://127.0.0.1:8000
    uv run python -m mobile_rfp_classifier.site upload SPACE  # publish to a Hugging Face Space
    uv run python -m mobile_rfp_classifier.site upload-list SPACE   # publish only today's list
    uv run python -m mobile_rfp_classifier.site fetch-model SPACE   # get the model from the Space
                                                                    # (used by the morning job)

SPACE is "username/space-name". Uploading needs a Hugging Face token with write access: from
`hf auth login` on your own PC, or the HF_TOKEN environment variable in the morning job.
Never put the token in a file in this project.

The page in build/site:
    index.html, app.js, model.js, textprep.js, style.css   from web/
    README.md                                              the Space's settings, from web/space_readme.md
    models/mobile-rfp/...                                  from models/web/mobile-rfp (export_onnx)
    data/latest.json                                       from data/daily (daily)
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil

import pandas as pd

from mobile_rfp_classifier.llm_label import NOTICES_PATH, PROJECT_ROOT

WEB = PROJECT_ROOT / "web"
SITE = PROJECT_ROOT / "build" / "site"
MODEL = PROJECT_ROOT / "models" / "web" / "mobile-rfp"
LIST = PROJECT_ROOT / "data" / "daily" / "latest.json"
PAGE_FILES = ["index.html", "app.js", "model.js", "textprep.js", "style.css"]
MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "cutoff.json", "onnx/model_fp16.onnx"]


def build() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)  # build/site is made only by this command
    (SITE / "models" / "mobile-rfp" / "onnx").mkdir(parents=True)
    for name in PAGE_FILES:
        shutil.copy2(WEB / name, SITE / name)
    shutil.copy2(WEB / "space_readme.md", SITE / "README.md")
    for name in MODEL_FILES:
        if not (MODEL / name).exists():
            raise SystemExit(f"Missing {MODEL / name}. Run export_onnx convert first.")
        shutil.copy2(MODEL / name, SITE / "models" / "mobile-rfp" / name)
    if LIST.exists():
        (SITE / "data").mkdir()
        shutil.copy2(LIST, SITE / "data" / "latest.json")
    else:
        print("No daily list yet: run the daily command to include one.")
    print(f"Built {SITE.relative_to(PROJECT_ROOT)}")


def check_data() -> None:
    """Python's answers for web/check.html to compare with the browser's."""
    from tokenizers import Tokenizer

    from mobile_rfp_classifier.inspect_raw import MOBILE_PATTERN
    from mobile_rfp_classifier.labeling_rules import apply_rules
    from mobile_rfp_classifier.transformer import PREDICTIONS_PATH, short_text

    if not SITE.exists():
        raise SystemExit("Run build first.")
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_truncation(512)
    df = pd.read_parquet(NOTICES_PATH, columns=["sol_key", "Title", "ClassificationCode", "NaicsCode", "Description",
                                                "is_candidate"])
    sample = pd.concat([df[df["is_candidate"]], df[~df["is_candidate"]].sample(1500, random_state=1)])
    text = []
    for i, r in enumerate(sample.itertuples()):
        t = short_text(r.Title, r.ClassificationCode, r.Description)
        has = bool(MOBILE_PATTERN.search(r.Title or "") or MOBILE_PATTERN.search(r.Description or ""))
        row = {"key": r.sol_key, "title": r.Title, "psc": r.ClassificationCode, "naics": r.NaicsCode,
               "desc": r.Description, "text": t, "has_keyword": has,
               "rule": apply_rules(pd.Series({"Title": r.Title, "Description": r.Description,
                                              "ClassificationCode": r.ClassificationCode,
                                              "NaicsCode": r.NaicsCode})) if has else None}
        if i % 4 == 0:
            row["ids"] = tok.encode(t).ids  # tokens for every 4th notice, to keep the file small
        text.append(row)
    notices = df.set_index("sol_key")
    model = [{"text": short_text(*notices.loc[p["sol_key"], ["Title", "ClassificationCode", "Description"]]),
              "probabilities": p["probabilities"]}
             for p in json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))["test"]]
    (SITE / "check").mkdir(exist_ok=True)
    shutil.copy2(WEB / "check.html", SITE / "check.html")
    (SITE / "check" / "cases.json").write_text(json.dumps({"text": text, "model": model}), encoding="utf-8")
    print(f"{len(text)} notices and {len(model)} test notices -> {(SITE / 'check').relative_to(PROJECT_ROOT)}")


def serve(port: int = 8000) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    # Windows can map .js to the wrong type, and browsers then refuse to run it.
    handler.func.extensions_map.update({".js": "text/javascript", ".json": "application/json",
                                        ".onnx": "application/octet-stream", ".wasm": "application/wasm"})
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Open http://127.0.0.1:{port}/  (only this PC can reach it). Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")


def upload(space: str, only_list: bool) -> None:
    from huggingface_hub import HfApi, get_token

    if not get_token():
        raise SystemExit("Sign in first: run `hf auth login`, or set the HF_TOKEN environment variable.")
    api = HfApi()
    if only_list:
        if not LIST.exists():
            raise SystemExit("No list to upload: run the daily command first.")
        api.upload_file(path_or_fileobj=str(LIST), path_in_repo="data/latest.json", repo_id=space,
                        repo_type="space", commit_message="Update this week's list")
    else:
        if (SITE / "check").exists() or (SITE / "check.html").exists():
            raise SystemExit("build/site holds test files. Run build again before uploading.")
        api.upload_folder(folder_path=str(SITE), repo_id=space, repo_type="space", commit_message="Update the page")
    print(f"Uploaded to https://huggingface.co/spaces/{space}")


def fetch_model(space: str) -> None:
    """Download the model files the page uses, so the morning job scores exactly as the page does."""
    from huggingface_hub import hf_hub_download

    for name in MODEL_FILES:
        path = hf_hub_download(space, f"models/mobile-rfp/{name}", repo_type="space")
        (MODEL / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, MODEL / name)
    print(f"Model files -> {MODEL.relative_to(PROJECT_ROOT)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "check-data", "serve", "upload", "upload-list", "fetch-model"])
    p.add_argument("space", nargs="?", help='Hugging Face Space, as "username/space-name"')
    a = p.parse_args()
    if a.step in ("upload", "upload-list", "fetch-model") and not a.space:
        p.error("give the Space name")
    if a.step == "build":
        build()
    elif a.step == "check-data":
        check_data()
    elif a.step == "serve":
        serve()
    elif a.step == "fetch-model":
        fetch_model(a.space)
    else:
        upload(a.space, a.step == "upload-list")


if __name__ == "__main__":
    main()
