"""Audit saved split, deletions, predictions and derived holdout diagnostics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/baseline"
CLUSTERS = np.arange(4)


def check_splits():
    split = json.loads((BASE / "split.json").read_text())
    partitions = pd.read_csv(BASE / "sample_indices.csv").set_index("row_id")
    train, holdout = set(split["train"]), set(split["holdout"])
    assert len(train) == len(split["train"]) == 2400
    assert len(holdout) == len(split["holdout"]) == 600
    assert not train & holdout
    assert train | holdout == set(partitions.index) and partitions.index.is_unique
    assert set(partitions.index[partitions.partition == "train"]) == train
    assert set(partitions.index[partitions.partition == "holdout"]) == holdout
    assert np.array_equal(partitions.index, partitions.dedup_keep_id)
    removals = pd.read_csv(BASE / "removed_indices.csv")
    assert set(removals.run) == {"drop_101", "drop_102", "drop_103"}
    for seed, group in removals.groupby("removal_seed"):
        assert len(group) == group.row_id.nunique() == 480
        assert set(group.row_id) <= train
        expected = np.random.default_rng(seed).choice(split["train"], 480, replace=False)
        assert set(group.row_id) == set(expected)
    return split["holdout"]


def check_experiment(directory, holdout):
    predictions = pd.read_csv(directory / "predictions.csv")
    metrics = pd.read_csv(directory / "metrics.csv")
    sizes = pd.read_csv(directory / "cluster_sizes.csv")
    transitions = pd.read_csv(directory / "transitions.csv")
    mapping = pd.read_csv(directory / "cluster_mapping.csv")
    assert np.array_equal(predictions.row_id, holdout)
    assert metrics.run.is_unique
    for row in metrics.itertuples():
        assert row.n_holdout == len(holdout)
        assert row.n_train == (1920 if row.series == "drop" else 2400)
        run_labels = predictions[row.run]
        expected_ari = adjusted_rand_score(predictions.base, run_labels)
        assert np.isclose(row.ari, expected_ari, rtol=0, atol=1e-11)
        raw_grid = confusion_matrix(predictions.base, run_labels, labels=CLUSTERS)
        base_ids, run_ids = linear_sum_assignment(raw_grid, maximize=True)
        run_mapping = mapping.loc[mapping.run.eq(row.run)].sort_values("raw_cluster")
        assert np.array_equal(run_mapping.raw_cluster, CLUSTERS)
        assert np.array_equal(run_mapping.aligned_cluster.to_numpy()[run_ids], base_ids)
        aligned = run_mapping.aligned_cluster.to_numpy()[run_labels]
        assert np.array_equal(aligned, predictions[row.run + "_aligned"])
        assert row.changed == int((predictions.base != aligned).sum())
        counts = sizes.loc[sizes.run.eq(row.run)].sort_values("aligned_cluster")
        assert counts.n_train.sum() == row.n_train
        assert np.array_equal(counts.n_holdout, np.bincount(aligned, minlength=4))
        grid = transitions.loc[transitions.run.eq(row.run)].pivot(
            index="base_cluster", columns="aligned_cluster", values="n_holdout"
        )
        assert np.array_equal(grid, confusion_matrix(predictions.base, aligned, labels=CLUSTERS))
    summary = metrics.loc[metrics.series != "base"].groupby("series").ari.agg(
        ["mean", "median", "std", "min", "max"]
    )
    print(directory.name)
    print(summary.round(4).to_string())
    return predictions.base


if __name__ == "__main__":
    holdout = check_splits()
    baseline = check_experiment(BASE, holdout)
    cleaned = check_experiment(ROOT / "results/html", holdout)
    print(f"ARI between the two baselines: {adjusted_rand_score(baseline, cleaned):.4f}")
