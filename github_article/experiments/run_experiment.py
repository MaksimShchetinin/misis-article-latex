"""Measure agreement of AG News clusterings on a fixed holdout."""
import argparse
import hashlib
import json
import platform
import re
import shutil
import tempfile
import urllib.request
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

DATA_URL = (
    "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/"
    "555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv/train.csv"
)
DATA_SHA256 = "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"
SAMPLE_SEED, SPLIT_SEED, BASE_SEED = 42, 43, 44
DROP_SEEDS = (101, 102, 103)
INIT_SEEDS = (201, 202, 203)
CLUSTERS = np.arange(4)
TFIDF = dict(stop_words="english", min_df=2, ngram_range=(1, 1), norm="l2")
KMEANS = dict(n_clusters=4, n_init=10, init="k-means++", algorithm="lloyd")
DEPENDENCIES = ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")


def prepare_data(csv_path):
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=csv_path.parent) as temp_dir:
            temporary = Path(temp_dir) / "train.csv"
            with urllib.request.urlopen(DATA_URL, timeout=45) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != DATA_SHA256:
                raise ValueError("Downloaded AG News train.csv has an unexpected SHA-256")
            temporary.replace(csv_path)
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Expected the canonical AG News train.csv from the documented mirror")
    data = pd.read_csv(csv_path, names=["label", "headline", "description"], keep_default_na=False)
    assert data.groupby("label").size().to_dict() == {i: 30000 for i in range(1, 5)}
    rng = np.random.default_rng(SAMPLE_SEED)
    ids = np.concatenate([
        rng.choice(group.index.to_numpy(), size=750, replace=False)
        for _, group in data.groupby("label", sort=True)
    ])
    sample = data.loc[np.sort(ids), ["headline", "description"]].copy()
    sample["text"] = sample["headline"] + " " + sample["description"]
    sample["dedup_key"] = sample["text"].map(lambda s: re.sub(r"\s+", " ", s).strip().casefold())
    sample["dedup_keep_id"] = sample.groupby("dedup_key", sort=False)["text"].transform(
        lambda group: group.index[0]
    )
    unique = sample.index[sample.index == sample["dedup_keep_id"]]
    train, hold = train_test_split(unique.to_numpy(), test_size=0.2, random_state=SPLIT_SEED)
    sample["partition"] = "duplicate"
    sample.loc[train, "partition"] = "train"
    sample.loc[hold, "partition"] = "holdout"
    assert len(set(train) & set(hold)) == 0
    return sample, train, hold


def plot_metrics(metrics, sizes, figures):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"drop": "#23766a", "init": "#3d5eaa"}
    comparisons = metrics.loc[metrics["series"] != "base"]
    labels = [f"{'Удаление' if r.series == 'drop' else 'Инициализация'} {r.run.split('_')[1]}"
              for r in comparisons.itertuples()]
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    y = np.arange(len(labels))
    ax.axvline(0, linewidth=1, color="#9b9b9b")
    ax.scatter(comparisons.ari, y, s=60, c=comparisons.series.map(colors), zorder=3)
    for index, value in enumerate(comparisons.ari):
        ax.annotate(f"{value:.3f}", (value, index), xytext=(7, 0),
                    textcoords="offset points", va="center")
    ax.set(yticks=y, yticklabels=labels, xlim=(min(-0.05, comparisons.ari.min() - 0.05), 1.12),
           xlabel="ARI относительно базовой модели",
           title="Устойчивость разбиения проверочных новостей")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.25)
    fig.savefig(figures / "ari_comparison.png", dpi=180)
    plt.close(fig)

    counts = sizes.pivot(index="run", columns="aligned_cluster", values="n_holdout")
    counts = counts.reindex(metrics.run)
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    counts.plot.bar(stacked=True, ax=ax, color=["#3d5eaa", "#23766a", "#c16a25", "#925395"], rot=0)
    ax.set(xlabel="Запуск", ylabel="Число проверочных документов",
           title="Размеры кластеров после сопоставления с базовой моделью")
    ax.legend(title="Номер кластера", ncols=4, loc="upper center", bbox_to_anchor=(.5, -.16))
    fig.savefig(figures / "cluster_sizes.png", dpi=180)
    plt.close(fig)


def run_experiment(sample, train, hold, results, figures):
    vectorizer = TfidfVectorizer(**TFIDF)
    x_train = vectorizer.fit_transform(sample.loc[train, "text"])
    x_hold = vectorizer.transform(sample.loc[hold, "text"])
    terms = vectorizer.get_feature_names_out()
    n_remove = len(train) // 5
    full = np.arange(len(train))
    configs = [("base", "base", BASE_SEED, None)]
    configs += [(f"drop_{seed}", "drop", BASE_SEED, seed) for seed in DROP_SEEDS]
    configs += [(f"init_{seed}", "init", seed, None) for seed in INIT_SEEDS]
    predictions = pd.DataFrame({"row_id": hold})
    removals, metrics, sizes, words, examples, flows, maps = [], [], [], [], [], [], []
    for name, series, model_seed, drop_seed in configs:
        removed = np.array([], dtype=int)
        if drop_seed is not None:
            removed = np.sort(np.random.default_rng(drop_seed).choice(full, n_remove, replace=False))
        kept = np.setdiff1d(full, removed, assume_unique=True)
        removals.extend((name, drop_seed, row) for row in train[removed])
        model = KMeans(**KMEANS, random_state=model_seed)
        model.fit(x_train[kept])
        labels = model.predict(x_hold)
        predictions[name] = labels
        if series == "base":
            baseline = labels
        table = confusion_matrix(baseline, labels, labels=CLUSTERS)
        base_ids, run_ids = linear_sum_assignment(table, maximize=True)
        mapping = np.empty(len(CLUSTERS), dtype=int)
        mapping[run_ids] = base_ids
        aligned = mapping[labels]
        predictions[f"{name}_aligned"] = aligned
        ari = adjusted_rand_score(baseline, labels)
        assert np.isclose(ari, adjusted_rand_score(baseline, aligned))
        metrics.append((name, series, model_seed, drop_seed, len(kept), len(hold),
                        ari, int(np.count_nonzero(baseline != aligned))))
        flows.extend((name, old, new, int(np.count_nonzero((baseline == old) & (aligned == new))))
                     for old in CLUSTERS for new in CLUSTERS)
        # Distances are used only for post-hoc diagnostics on the fixed holdout.
        distances = model.transform(x_hold)
        nearest = np.sort(distances, axis=1)
        gaps = nearest[:, 1] - nearest[:, 0]
        for raw_cluster in CLUSTERS:
            cluster = mapping[raw_cluster]
            maps.append((name, raw_cluster, cluster))
            sizes.append((name, raw_cluster, cluster, int(np.count_nonzero(model.labels_ == raw_cluster)),
                          int(np.count_nonzero(labels == raw_cluster))))
            weights = model.cluster_centers_[raw_cluster]
            top = np.argsort(-weights, kind="stable")[:12]
            words.extend((name, cluster, rank, terms[i], weights[i])
                         for rank, i in enumerate(top, 1))
            members = np.flatnonzero(labels == raw_cluster)
            if series == "base":
                center_order = members[np.argsort(distances[members, raw_cluster], kind="stable")]
                gap_order = members[np.argsort(gaps[members], kind="stable")]
                selected = [("prototype", i) for i in center_order[:3]]
                selected += [("small_margin", i) for i in gap_order[:3]]
            else:
                changed = members[baseline[members] != aligned[members]]
                order = changed[np.argsort(gaps[changed], kind="stable")]
                selected = [("changed", i) for i in order[:3]]
            for kind, i in selected:
                runner_up = mapping[np.argsort(distances[i], kind="stable")[1]]
                examples.append((name, kind, hold[i], baseline[i], cluster, runner_up,
                                 gaps[i], sample.at[hold[i], "headline"]))

    def save(filename, rows, columns):
        frame = pd.DataFrame(rows, columns=columns.split())
        frame.to_csv(results / filename, index=False, float_format="%.12g")
        return frame

    metrics = save("metrics.csv", metrics, "run series kmeans_seed removal_seed n_train n_holdout ari changed")
    sizes = save("cluster_sizes.csv", sizes, "run raw_cluster aligned_cluster n_train n_holdout")
    save("cluster_terms.csv", words, "run aligned_cluster rank term centroid_weight")
    save("representative_examples.csv", examples,
         "run kind row_id base_cluster aligned_cluster second_cluster margin headline")
    save("transitions.csv", flows, "run base_cluster aligned_cluster n_holdout")
    save("cluster_mapping.csv", maps, "run raw_cluster aligned_cluster")
    save("removed_indices.csv", removals, "run removal_seed row_id")
    predictions.to_csv(results / "predictions.csv", index=False)
    sample[["dedup_keep_id", "partition"]].rename_axis("row_id").to_csv(results / "sample_indices.csv")
    (results / "split.json").write_text(json.dumps({"train": train.tolist(), "holdout": hold.tolist()},
                                                   indent=2) + "\n")
    params = dict(dataset="AG News train", dataset_url=DATA_URL, sha256=DATA_SHA256,
                  per_label=750, sample_seed=SAMPLE_SEED, split_seed=SPLIT_SEED, split_fraction=0.2,
                  baseline_seed=BASE_SEED, removal_fraction=0.2, removal_seeds=DROP_SEEDS,
                  init_seeds=INIT_SEEDS, removed_per_run=n_remove, tfidf=TFIDF, kmeans=KMEANS,
                  tfidf_features=len(terms), n_zero_holdout=int(np.count_nonzero(x_hold.getnnz(axis=1) == 0)),
                  partitions=sample["partition"].value_counts().to_dict(), threads=1,
                  python=platform.python_version(), platform=platform.platform(),
                  packages={package: version(package) for package in DEPENDENCIES})
    (results / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    plot_metrics(metrics, sizes, figures)
    print(metrics.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True,
                        help="Path to AG News train.csv. Download the pinned mirror if absent.")
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--output-dir", type=Path, default=root,
                        help="Directory for results/ and figures/ (default: project root).")
    args = parser.parse_args()
    results = args.output_dir / "results"
    figures = args.output_dir / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    sample, train, hold = prepare_data(args.csv)
    with threadpool_limits(limits=1):
        run_experiment(sample, train, hold, results, figures)


if __name__ == "__main__":
    main()
