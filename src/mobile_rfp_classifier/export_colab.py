"""Pack everything the Colab notebook needs into one upload file.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.export_colab

The bundle holds the exact prompt, answer format and settings used on the PC, plus the
text of each notice, so Colab runs the same task on different hardware.

Privacy: the text goes to Google's servers, so email addresses and phone numbers are
masked first. Names inside descriptions are NOT masked (the notices are public).
"""

from __future__ import annotations

import json
import re

from mobile_rfp_classifier.llm_label import (
    ANSWER_SCHEMA, LABELS, NOTICES_PATH, PROJECT_ROOT, SEED,
    candidates_for_llm, guidelines_version, notice_text, system_prompt,
)

BUNDLE_PATH = NOTICES_PATH.parent / "colab_bundle.json"

EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
PHONE_RE = re.compile(
    r"(?<![\d\-])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}(?![\d\-])"  # US
    r"|\+\d[\d\s().\-]{7,}\d"                                                             # +country code
)


def mask(text: str) -> str:
    return PHONE_RE.sub("[PHONE]", EMAIL_RE.sub("[EMAIL]", text))


def main() -> None:
    notices = []
    # Same shuffled order as the PC run.
    for _, r in candidates_for_llm().sample(frac=1, random_state=SEED).iterrows():
        text, cut = notice_text(r)
        notices.append({"sol_key": r["sol_key"], "text": mask(text), "desc_cut": cut})
    bundle = {
        "guidelines_version": guidelines_version(),
        "system_prompt": system_prompt(),
        "answer_schema": ANSWER_SCHEMA,
        "labels": LABELS,
        "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192},  # same as llm_label.ask
        "notices": notices,
    }
    BUNDLE_PATH.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"{len(notices):,} notices -> {BUNDLE_PATH.relative_to(PROJECT_ROOT)} "
          f"({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
