"""Build an inductive topic-modeling corpus from a Wikinews XML dump."""
import argparse
import bz2
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
import xml.etree.ElementTree as ET

import mwparserfromhell

TOPICS = {
    "economy and business": "economy",
    "crime and law": "law",
    "culture and entertainment": "culture",
    "disasters and accidents": "disasters",
    "education": "education",
    "environment": "environment",
    "health": "health",
    "politics and conflicts": "politics",
    "science and technology": "science",
    "sports": "sports",
    "weather": "weather",
}
CATEGORY = re.compile(r"\[\[Category\s*:\s*([^|\]]+)", re.I)
DATE = re.compile(r"\{\{\s*date\s*\|\s*([^}|]+)", re.I)
END = re.compile(r"(?im)^(?:\s*==+\s*(?:sources?|related (?:news|articles)|external links?|see also|sister links|notes|references)\b|\s*\{\{\s*(?:source|reuters|AP)\s*\|)")
WORDS = re.compile(r"[a-z0-9]+")
START, STOP = "2005-09-25", "2024-12-15"


def clean(raw):
    raw = END.split(raw, maxsplit=1)[0]
    raw = re.sub(r"(?i)\[\[(?:File|Image|Category):.*?\]\]", "", raw)
    parsed = mwparserfromhell.parse(raw)
    for link in parsed.filter_wikilinks():
        if ":" in str(link.title) and parsed.contains(link):
            parsed.remove(link)
    return " ".join(parsed.strip_code(normalize=True, collapse=True).split())


def stream(dump, counts):
    with bz2.open(dump, "rb") as source:
        events = ET.iterparse(source, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or not page.tag.endswith("}page"):
                continue
            if page.findtext("{*}ns") == "0" and page.find("{*}redirect") is None:
                title = page.findtext("{*}title")
                raw = page.findtext("{*}revision/{*}text") or ""
                cats = {v.strip().casefold() for v in CATEGORY.findall(raw)}
                counts["main_pages"] += 1
                published = "published" in cats or re.search(r"\{\{\s*publish\s*[|}]", raw, re.I)
                if published:
                    counts["published"] += 1
                    for cat in cats:
                        counts["category:" + cat] += 1
                date = DATE.search(raw)
                if published and date:
                    try:
                        day = datetime.strptime(date[1].strip(), "%B %d, %Y").date().isoformat()
                    except ValueError:
                        day = ""
                    labels = {TOPICS[v] for v in cats & TOPICS.keys()}
                    if START <= day <= STOP and len(labels) == 1:
                        text = clean(raw)
                        if len(WORDS.findall(text.lower())) >= 70 and not re.search(
                            r"\{\{\s*(?:copyvio|public domain|translation required)\b", raw, re.I
                        ):
                            rid = page.findtext("{*}revision/{*}id")
                            yield {
                                "document_id": "enwikinews:" + page.findtext("{*}id"),
                                "revision_id": rid,
                                "source": "English Wikinews",
                                "source_url": "https://en.wikinews.org/wiki/" + quote(title.replace(" ", "_")),
                                "revision_url": f"https://en.wikinews.org/w/index.php?oldid={rid}",
                                "published_at": day,
                                "title": title,
                                "text": text,
                                "language": "en",
                                "topic_label": next(iter(labels)),
                                "label_source": "Wikinews editorial category (weak)",
                                "license": "See revision and site copyright notice; archive metadata only for redistribution",
                            }
            root.remove(page)


def deduplicate(rows, counts):
    # Compare exact normalized texts globally, plus near duplicates via shared 5-word shingles.
    seen = set()
    index = defaultdict(list)
    signatures = []
    kept = []
    for row in rows:
        words = WORDS.findall(row["text"].lower())
        fingerprint = hashlib.sha256(" ".join(words).encode()).digest()
        if fingerprint in seen:
            counts["exact_duplicates"] += 1
            continue
        seen.add(fingerprint)
        shingles = {
            int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode(), digest_size=8).digest())
            for i in range(len(words) - 4)
        }
        overlap = Counter(other for shingle in shingles for other in index.get(shingle, ()))
        if any(n / (len(shingles) + len(signatures[j]) - n) >= .65 for j, n in overlap.items()):
            counts["near_duplicates"] += 1
            continue
        for shingle in shingles:
            index[shingle].append(len(kept))
        signatures.append(shingles)
        kept.append(row)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-documents", type=int, default=7000)
    args = parser.parse_args()
    counts = Counter()
    rows = sorted(stream(args.dump, counts), key=lambda r: (r["published_at"], r["document_id"]))
    counts["eligible_before_deduplication"] = len(rows)
    rows = deduplicate(rows, counts)
    counts["eligible_after_deduplication"] = len(rows)
    if len(rows) > args.max_documents:
        # A hash sample independent of the thematic labels and publication dates.
        rows = sorted(rows, key=lambda row: hashlib.sha256(row["document_id"].encode()).digest())[:args.max_documents]
        rows.sort(key=lambda r: (r["published_at"], r["document_id"]))
    if len(rows) < 100:
        raise ValueError(f"Only {len(rows)} eligible rows; inspect archive conventions and the category audit")
    train_end = rows[int(len(rows) * .70)]["published_at"]
    valid_end = rows[int(len(rows) * .85)]["published_at"]
    for row in rows:
        day = row["published_at"]
        row["split"] = "train" if day < train_end else "validation" if day < valid_end else "test"
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("corpus", "manifest"):
        with (args.output / f"{name}.jsonl").open("w") as out:
            for row in rows:
                payload = row if name == "corpus" else {k: v for k, v in row.items() if k != "text"}
                out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stats = {
        "dump": args.dump.name,
        "sha256": hashlib.file_digest(args.dump.open("rb"), "sha256").hexdigest(),
        "counts": {k: v for k, v in counts.items() if not k.startswith("category:")},
        "top_archive_categories": dict(Counter({k[9:]: v for k, v in counts.items() if k.startswith("category:")}).most_common(40)),
        "splits": {
            s: dict(Counter(r["topic_label"] for r in rows if r["split"] == s))
            for s in ("train", "validation", "test")
        },
        "period": [rows[0]["published_at"], rows[-1]["published_at"]],
        "cutoffs": [train_end, valid_end],
    }
    (args.output / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
