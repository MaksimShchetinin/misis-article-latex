"""Aggregate actual seed files and create publication figures and a blind audit sample."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from models import read_config

METHODS = ["LDA", "NMF", "K-Means", "BERTopic", "A: Microclusters",
           "B: Descriptions only", "C: Document merging", "D: Hybrid"]
C, D = METHODS[-2:]
FIG_NAMES = ["LDA", "NMF", "K-Means", "BERTopic", "Исходное разбиение", "Описание без слияния",
             "Слияние по текстам", "Гибридный метод"]
RUBRIC_NAMES = {
    "politics": "Политика", "sports": "Спорт", "law": "Право",
    "disasters": "Происшествия", "culture": "Культура", "science": "Наука",
    "health": "Здоровье", "economy": "Экономика", "environment": "Экология",
    "weather": "Погода", "education": "Образование",
}


def format_metric(x, digits=3):
    return f"{x:.{digits}f}".replace(".", "{,}")


def comparisons(runs, index, config):
    y = np.array([row["topic_label"] for row in index["test"]])
    months = np.array([int(r["published_at"][:4]) * 12 + int(r["published_at"][5:7]) - 1
                      for r in index["test"]])
    blocks = [np.flatnonzero(months // config["bootstrap_months"] == block)
              for block in np.unique(months // config["bootstrap_months"])]
    outputs = {}
    rng = np.random.default_rng(config["bootstrap_seed"])
    samples = [np.concatenate([blocks[b] for b in rng.integers(len(blocks), size=len(blocks))])
               for _ in range(config["bootstrap_repetitions"])]
    comparison_methods = (C, "A: Microclusters", "K-Means")
    for reference in comparison_methods:
        outputs[reference] = {}
        pairs = [(np.array(run["methods"][D]["predictions"]), np.array(run["methods"][reference]["predictions"]))
                 for run in runs]
        for tag, score in (("ari", adjusted_rand_score), ("nmi", normalized_mutual_info_score)):
            estimates = [np.mean([score(y[p], hy[p]) - score(y[p], base[p]) for hy, base in pairs])
                         for p in samples]
            outputs[reference][tag] = {
                "mean_delta": float(np.mean([score(y, hy) - score(y, base) for hy, base in pairs])),
                "percentile_95": np.quantile(estimates, [.025, .975]).tolist(),
            }
    return {"nonempty_calendar_blocks": len(blocks), "comparisons_hybrid_minus_reference": outputs}


def error_analysis(runs, index):
    y = np.array([r["topic_label"] for r in index["test"]])
    i, j = np.triu_indices(y.size, 1)
    same = y[i] == y[j]
    # Give category-level detection rates only for categories represented by at least one pair.
    output = {}
    for method in (C, D):
        false_links, splits = [], []
        recalls = defaultdict(list)
        for run in runs:
            p = np.array(run["methods"][method]["predictions"])
            linked = p[i] == p[j]
            false_links.append(float((~same & linked).sum() / linked.sum()))
            splits.append(float((same & ~linked).sum() / same.sum()))
            for label in sorted(set(y)):
                group = same & (y[i] == label)
                if group.any():
                    recalls[label].append(float(linked[group].mean()))
        output[method] = {"fraction_cross_category_among_links": float(np.mean(false_links)),
                          "fraction_split_among_same_category": float(np.mean(splits)),
                          "same_category_pair_recall": {k: float(np.mean(v)) for k, v in recalls.items()}}
    return output


def audit_file(path, runs, index, corpus):
    """Sample pairs where methods disagree and an independently sampled control group."""
    run = runs[0]
    meta = {r["document_id"]: r for r in corpus}
    test = index["test"]
    i, j = np.triu_indices(len(test), 1)
    base = np.array(run["methods"][C]["predictions"])
    hybrid = np.array(run["methods"][D]["predictions"])
    c_same, d_same = base[i] == base[j], hybrid[i] == hybrid[j]
    rng = np.random.default_rng(108)
    picks = []
    for mask in (c_same & ~d_same, ~c_same & d_same, c_same & d_same, ~c_same & ~d_same):
        candidates = np.flatnonzero(mask)
        picks.extend(rng.choice(candidates, size=min(len(candidates), 15), replace=False))
    rng.shuffle(picks)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id", "title_1", "revision_url_1", "title_2", "revision_url_2",
                         "same_topic", "evidence", "ambiguous"])
        for n, k in enumerate(picks, start=1):
            a, b = [meta[test[t]["document_id"]] for t in (i[k], j[k])]
            writer.writerow([f"P{n:02}", a["title"], a["revision_url"], b["title"], b["revision_url"], "", "", ""])
    description_ids = rng.choice(len(run["descriptions"]), size=min(20, len(run["descriptions"])), replace=False)
    with path.with_name("annotation-descriptions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["description_id", "output", "headline_1", "headline_2", "headline_3", "headline_4",
                         "headline_5", "relevance", "unsupported_claim", "evidence"])
        for k in description_ids:
            titles = run["representative_headlines"][k]
            response = run["descriptions"][k]["raw"]
            # Keep raw source text safe when opened by a spreadsheet application.
            values = [("'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v) for v in [response, *titles]]
            writer.writerow([f"T{k+1:02}", *values, *([""] * (5-len(titles))), "", "", ""])


def figures(out, runs, lock, stats):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, axis = plt.subplots(figsize=(3.38, 2.45), layout="constrained")
    y = np.arange(len(METHODS))
    for offset, tag, color in ((-.145, "ari", "#285273"), (.145, "nmi", "#b76531")):
        values = [[r["methods"][m][tag] for r in runs] for m in METHODS]
        means = [np.mean(v) for v in values]
        axis.barh(y+offset, means, height=.28, color=color, label=tag.upper())
        for j, v in enumerate(values):
            axis.scatter(v, np.full(len(v), j+offset), c="#131e28", s=5, zorder=5)
    axis.set_yticks(y, FIG_NAMES)
    axis.invert_yaxis()
    axis.set_xlabel("Согласие с рубриками")
    axis.grid(axis="x", alpha=.22)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncols=2, fontsize=7, frameon=False)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(3.38, 2.55), layout="constrained")
    grid = lock["grid"]
    taus = sorted({r["threshold"] for r in grid})
    budgets = sorted({r["topics"] for r in grid})
    for r in grid:
        x, y = budgets.index(r["topics"]), taus.index(r["threshold"])
        if r["feasible"]:
            score = np.mean([s["hybrid"]["ari"] for s in r["runs"]])
            axis.scatter(x, y, marker="s", color="#285273", s=420)
            axis.text(x, y, f"{score:.3f}".replace(".", ","), ha="center", va="center", color="white", fontsize=6)
        else:
            axis.scatter(x, y, color="#a6a6a6", marker="x", s=15)
    axis.set_xticks(range(len(budgets)), budgets)
    axis.set_yticks(range(len(taus)), [f"{t:.2f}".replace(".", ",") for t in taus])
    axis.set(xlabel="Бюджет тематик", ylabel="Порог сходства")
    axis.set_xlim(-.55, len(budgets)-.45)
    axis.set_ylim(-.5, len(taus)-.5)
    axis.set_title("Число в ячейке — средний ARI", fontsize=8)
    axis.grid(alpha=.22)
    fig.savefig(out / "sensitivity.pdf")
    plt.close(fig)

    splits = stats["splits"]
    labels = sorted(splits["train"], key=lambda label: -sum(splits[s].get(label, 0) for s in splits))
    fig, axis = plt.subplots(figsize=(3.38, 2.55), layout="constrained")
    left = np.zeros(len(labels))
    for split, name, color in zip(("train", "validation", "test"), ("Обучение", "Валидация", "Контроль"),
                                  ("#285273", "#c79c63", "#a54842")):
        vals = np.array([splits[split].get(label, 0) for label in labels])
        axis.barh(range(len(labels)), vals, left=left, label=name, color=color)
        left += vals
    axis.set_yticks(range(len(labels)), [RUBRIC_NAMES[label] for label in labels])
    axis.invert_yaxis()
    axis.set_xlabel("Число документов")
    axis.legend(fontsize=7)
    fig.savefig(out / "dataset.pdf")
    plt.close(fig)


def create_tables(out, summary, test):
    names = {
        "A: Microclusters": "A. Микрокластеры", "B: Descriptions only": "B. Только описания",
        C: "C. Слияние по текстам", D: "D. Гибридный метод",
    }
    with (out / "metric-rows.tex").open("w") as stream:
        for method in METHODS:
            row = summary["methods"][method]
            vals = [format_metric(row[k]["mean"]) for k in ("ari", "nmi", "npmi")]
            stream.write(" & ".join([names.get(method, method), *vals,
                         format_metric(100*row["coverage"]["mean"], 1)]) + r" \\" + "\n")
    with (out / "efficiency-rows.tex").open("w") as stream:
        for method in METHODS:
            row = summary["methods"][method]
            vals = [format_metric(row[k]["mean"], 2) for k in ("training_topics", "diversity", "seconds_excluding_document_encoding")]
            stream.write(" & ".join([names.get(method, method), *vals]) + r" \\" + "\n")
    counts = Counter(document["topic_label"] for document in test)
    control = summary["error_analysis"][C]["same_category_pair_recall"]
    hybrid = summary["error_analysis"][D]["same_category_pair_recall"]
    with (out / "rubric-rows.tex").open("w", encoding="utf-8") as stream:
        for label in sorted(control.keys() & hybrid.keys(), key=lambda key: (-counts[key], key)):
            delta = f"{100 * (hybrid[label] - control[label]):+.2f}"
            if delta in {"+0.00", "-0.00"}:
                delta = "0.00"
            cells = [
                RUBRIC_NAMES[label], str(counts[label]),
                format_metric(100 * control[label], 2),
                format_metric(100 * hybrid[label], 2),
                delta.replace(".", "{,}"),
            ]
            stream.write(" & ".join(cells) + r" \\" + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("annotation", type=Path)
    args = parser.parse_args()
    cfg = read_config()
    lock = json.loads((args.results / "validation.json").read_text())
    fingerprint = hashlib.sha256((args.results / "validation.json").read_bytes()).hexdigest()
    runs = [json.loads((args.results / f"seed-{seed}.json").read_text()) for seed in cfg["seeds"]]
    if any(run["fingerprint"] != fingerprint for run in runs):
        raise ValueError("A result is inconsistent with the frozen validation")
    index = json.loads((args.results / "index.json").read_text())
    stats = json.loads((args.data / "summary.json").read_text())
    corpus = [json.loads(line) for line in (args.data / "manifest.jsonl").open()]
    summary = {"selected": lock["selected"], "counts": lock["counts"], "methods": {}}
    for method in METHODS:
        records = [run["methods"][method] for run in runs]
        assignments = [r["predictions"] for r in records]
        stability = [adjusted_rand_score(a, b) for a,b in itertools.combinations(assignments, 2)]
        summary["methods"][method] = {
            k: {"mean": float(np.mean([r[k] for r in records])),
                "sd_between_seeds": float(np.std([r[k] for r in records], ddof=1)),
                "runs": [r[k] for r in records]}
            for k in ("ari", "nmi", "npmi", "diversity", "coverage", "training_topics", "assigned_topics",
                      "seconds_excluding_document_encoding")
        }
        summary["methods"][method]["stability_mean_pairwise_ari"] = float(np.mean(stability))
    summary["embedding_seconds"] = lock["embedding_seconds"]
    summary["uncertainty"] = comparisons(runs, index, cfg)
    summary["error_analysis"] = error_analysis(runs, index)
    summary["valid_descriptions"] = sum(bool(r["phrase"]) for run in runs for r in run["descriptions"])
    summary["generated_descriptions"] = sum(len(run["descriptions"]) for run in runs)
    (args.results / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    args.figures.mkdir(parents=True, exist_ok=True)
    args.annotation.mkdir(parents=True, exist_ok=True)
    audit_file(args.annotation / "annotation-topic-pairs.csv", runs, index, corpus)
    figures(args.figures, runs, lock, stats)
    create_tables(args.results, summary, index["test"])


if __name__ == "__main__":
    main()
