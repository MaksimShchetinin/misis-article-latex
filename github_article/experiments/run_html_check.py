"""Repeat the original experiment after decoding HTML entities and stripping tags."""
import argparse
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from threadpoolctl import threadpool_limits

from run_experiment import prepare_data, run_experiment

TRUNCATED_ENTITY = re.compile(r"(?<![&\w])(#(?:\d+|[xX][0-9a-fA-F]+)|quot|apos|amp|lt|gt|nbsp);")


class VisibleText(HTMLParser):
    """Retain text nodes, discarding markup and attributes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def normalize_markup(value):
    repaired = TRUNCATED_ENTITY.sub(r"&\1;", value)
    parser = VisibleText()
    parser.feed(html.unescape(repaired))
    parser.close()
    return " ".join(" ".join(parser.parts).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Pinned AG News train CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results = args.output_dir / "results"
    figures = args.output_dir / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    sample, train, hold = prepare_data(args.csv)
    original = sample["text"].copy()
    sample["text"] = original.map(normalize_markup)
    with threadpool_limits(limits=1):
        run_experiment(sample, train, hold, results, figures)

    # Count changes and detect exact normalized text overlap across the fixed split.
    cleaned_train = set(sample.loc[train, "text"].str.casefold())
    cleaned_hold = sample.loc[hold, "text"].str.casefold()
    checks = {
        "changed_train": int((original.loc[train] != sample.loc[train, "text"]).sum()),
        "changed_holdout": int((original.loc[hold] != sample.loc[hold, "text"]).sum()),
        "holdout_rows_with_exact_text_overlap": int(cleaned_hold.isin(cleaned_train).sum()),
        "empty_texts": int(sample["text"].eq("").sum()),
        "truncated_entity_pattern": TRUNCATED_ENTITY.pattern,
    }
    (results / "preprocessing.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
