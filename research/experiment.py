"""Select a topic budget on the validation period, freeze it, then assess the test period."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import torch

from models import Describer, encode_news, load_encoder, read_config
from refinement import assign, hierarchy, unit


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def memberships(model, vocabulary, train, test):
    matrix = vocabulary.transform(train)
    target = vocabulary.transform(test)
    if isinstance(model, NMF):
        tfidf = TfidfTransformer().fit(matrix)
        matrix, target = tfidf.transform(matrix), tfidf.transform(target)
    return model.fit_transform(matrix).argmax(axis=1), model.transform(target).argmax(axis=1)


def metrics(y, pred):
    return {"ari": float(adjusted_rand_score(y, pred)),
            "nmi": float(normalized_mutual_info_score(y, pred)),
            "coverage": float(np.mean(pred >= 0)),
            "assigned_topics": int(len(set(pred) - {-1}))}


def topics_and_coherence(vocab, bag_train, bag_test, train_groups):
    words = vocab.get_feature_names_out()
    weighted = TfidfTransformer().fit_transform(bag_train)
    occurrence = bag_test.astype(bool).astype(int).tocsc()
    descriptions, scores, terms = {}, [], []
    for group in sorted(set(train_groups) - {-1}):
        profile = np.asarray(weighted[train_groups == group].sum(axis=0)).ravel()
        ids = np.argsort(-profile, kind="stable")[:10]
        descriptors = words[ids].tolist()
        descriptions[str(int(group))] = descriptors
        terms.extend(descriptors)
        binary = occurrence[:, ids]
        joint = (binary.T @ binary).toarray() / bag_test.shape[0]
        marginal = joint.diagonal()
        i, j = np.triu_indices(len(ids), 1)
        probability = joint[i, j]
        good = (probability > 0) & (probability < 1)
        values = np.full(len(i), -1.0)
        values[probability == 1] = 0.0
        values[good] = np.log(probability[good] / (marginal[i[good]] * marginal[j[good]])) / -np.log(probability[good])
        scores.extend(values)
    return {"npmi": float(np.mean(scores)) if scores else None,
            "diversity": len(set(terms)) / len(terms) if terms else None,
            "keywords": descriptions}


def prepare_seed(seed, x, titles, encoder, describer, config):
    start = perf_counter()
    labels = KMeans(n_clusters=config["microclusters"], n_init=5, random_state=seed).fit_predict(x)
    representatives = []
    for group in range(config["microclusters"]):
        indexes = np.flatnonzero(labels == group)
        similarity = x[indexes] @ unit(x[indexes].mean(axis=0))
        order = np.argsort(-similarity, kind="stable")[:config["representatives"]]
        representatives.append([titles[i] for i in indexes[order]])
    initial_seconds = perf_counter() - start
    responses = describer(representatives)
    valid = [j for j, r in enumerate(responses) if r["phrase"]]
    descriptions = np.zeros((len(responses), x.shape[1]), dtype=x.dtype)
    start = perf_counter()
    if valid:
        descriptions[valid] = encoder.encode([responses[j]["phrase"] for j in valid], normalize_embeddings=True)
    description_seconds = sum(r["seconds"] for r in responses) + perf_counter() - start

    cosine = config["center_cosine_floor"]
    minimum = min(config["target_topics"])
    start = perf_counter()
    doc_cuts, doc_merges = hierarchy(x, labels, None, 0, cosine, minimum)
    doc_seconds = perf_counter() - start
    all_cuts = {}
    for tau in config["description_thresholds"]:
        start = perf_counter()
        cuts, log = hierarchy(x, labels, descriptions, tau, cosine, minimum)
        all_cuts[tau] = (cuts, log, perf_counter() - start)
    return {"seed": seed, "initial": labels, "descriptions": responses, "representatives": representatives,
            "doc_cuts": doc_cuts, "doc_merges": doc_merges, "full": all_cuts, "initial_seconds": initial_seconds,
            "doc_seconds": doc_seconds, "description_seconds": description_seconds}


def validation(runs, x, xv, yv, config):
    records = []
    for tau in config["description_thresholds"]:
        for budget in config["target_topics"]:
            scores = []
            for run in runs:
                cut = run["full"][tau][0].get(budget)
                doc = run["doc_cuts"].get(budget)
                if cut is not None and doc is not None:
                    scores.append({
                        "seed": run["seed"],
                        "hybrid": metrics(yv, assign(x, cut, xv)),
                        "document_only": metrics(yv, assign(x, doc, xv)),
                    })
            records.append({"threshold": tau, "topics": budget, "runs": scores,
                            "feasible": len(scores) == len(runs)})
    available = [record for record in records if record["feasible"]]
    if not available:
        raise ValueError("No complete validation setting. Record the infeasibility before changing the validation grid.")
    selected = max(available, key=lambda a: (
        np.mean([r["hybrid"]["ari"] for r in a["runs"]]),
        np.mean([r["hybrid"]["nmi"] for r in a["runs"]]),
        a["threshold"], -a["topics"],
    ))
    return records, selected


def test_seed(run, selected, x, xt, train, test, y, vocabulary, config, results, fingerprint):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    seed = run["seed"]
    path = results / f"seed-{seed}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["fingerprint"] != fingerprint:
            raise ValueError(f"{path} belongs to another configuration or validation lock")
        return
    budget, tau = selected["topics"], selected["threshold"]
    full_cuts, full_merges, full_seconds = run["full"][tau]
    method_data = {}
    for name, labels, seconds in [
        ("A: Microclusters", run["initial"], run["initial_seconds"]),
        ("B: Descriptions only", run["initial"], run["initial_seconds"] + run["description_seconds"]),
        ("C: Document merging", run["doc_cuts"][budget], run["initial_seconds"] + run["doc_seconds"]),
        ("D: Hybrid", full_cuts[budget], run["initial_seconds"] + run["description_seconds"] + full_seconds),
    ]:
        start = perf_counter()
        pred = assign(x, labels, xt)
        method_data[name] = (labels, pred, seconds + perf_counter() - start)
    train_documents, test_documents = ([f'{r["title"]}. {r["text"]}' for r in part] for part in (train, test))

    for name, model in [
        ("LDA", LatentDirichletAllocation(n_components=budget, max_iter=15, random_state=seed, n_jobs=2)),
        ("NMF", NMF(n_components=budget, init="nndsvda", max_iter=300, tol=.001, random_state=seed)),
    ]:
        start = perf_counter()
        labels, pred = memberships(model, vocabulary, train_documents, test_documents)
        method_data[name] = (labels, pred, perf_counter() - start)

    start = perf_counter()
    km = KMeans(n_clusters=budget, n_init=5, random_state=seed)
    labels = km.fit_predict(x)
    method_data["K-Means"] = (labels, km.predict(xt), perf_counter() - start)

    start = perf_counter()
    topic_model = BERTopic(
        embedding_model=None, umap_model=UMAP(n_neighbors=15, n_components=5,
            min_dist=0.0, metric="cosine", random_state=seed, n_jobs=1),
        hdbscan_model=HDBSCAN(min_cluster_size=config["min_cluster_size"], min_samples=8,
            metric="euclidean", prediction_data=True, core_dist_n_jobs=1),
        vectorizer_model=CountVectorizer(stop_words="english", min_df=1), verbose=False,
    )
    labels, _ = topic_model.fit_transform(train_documents, embeddings=x)
    pred, _ = topic_model.transform(test_documents, embeddings=xt)
    method_data["BERTopic"] = (np.array(labels), np.array(pred), perf_counter() - start)

    bag_train, bag_test = vocabulary.transform(train_documents), vocabulary.transform(test_documents)
    methods = {}
    for name, (fit, pred, seconds) in method_data.items():
        methods[name] = {**metrics(y, pred),
                         **topics_and_coherence(vocabulary, bag_train, bag_test, fit),
                         "training_topics": int(len(set(fit) - {-1})),
                         "seconds_excluding_document_encoding": seconds,
                         "predictions": pred.tolist(), "training_assignments": fit.tolist()}

    result = {
        "fingerprint": fingerprint, "seed": seed, "methods": methods,
        "descriptions": run["descriptions"], "representative_headlines": run["representatives"],
        "document_merges": [m for m in run["doc_merges"] if m["topics"] >= budget],
        "hybrid_merges": [m for m in full_merges if m["topics"] >= budget],
    }
    write_json(path, result)
    print(f"Test seed {seed}: " + ", ".join(f"{n}={v['ari']:.4f}" for n, v in methods.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu"))
    parser.add_argument("--stage", choices=("validate", "test"), required=True)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    lock = args.results / "validation.json"
    if args.stage == "validate" and lock.exists():
        raise ValueError("Validation already frozen here. Reuse it for testing.")
    if args.stage == "test" and not lock.exists():
        raise ValueError("Complete validation before test evaluation.")
    cfg = read_config()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    code = [Path(__file__), Path(__file__).with_name("refinement.py"), Path(__file__).with_name("models.py"),
            Path(__file__).with_name("description_prompt.txt")]
    provenance = {
        "config": cfg, "data_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
        "device": args.device, "platform": platform.platform(),
    }
    if lock.exists():
        saved = json.loads(lock.read_text())
        if saved["provenance"] != provenance:
            raise ValueError("Validation lock differs from the current input or environment.")
    rows = [json.loads(line) for line in args.corpus.open()]
    parts = defaultdict(list)
    for i, row in enumerate(rows):
        parts[row["split"]].append(i)
    encoder = load_encoder(cfg, args.models, args.device)
    vectors, embedding_seconds = encode_news(rows, encoder, args.cache, cfg, args.device)
    x = vectors[parts["train"]]
    train = [rows[i] for i in parts["train"]]
    describer = Describer(cfg, args.models, args.cache, args.device)
    titles = [r["title"] for r in train]
    with threadpool_limits(limits=4):
        runs = []
        for seed in cfg["seeds"]:
            print(f"Preparing seed {seed}", flush=True)
            runs.append(prepare_seed(seed, x, titles, encoder, describer, cfg))
        if args.stage == "validate":
            indexes = parts["validation"]
            records, best = validation(runs, x, vectors[indexes],
                                       [rows[i]["topic_label"] for i in indexes], cfg)
            write_json(lock, {"provenance": provenance, "counts": {k: len(v) for k,v in parts.items()},
                             "embedding_seconds": embedding_seconds, "selected": best, "grid": records})
            print("Validation frozen:", best, flush=True)
            return
        indexes = parts["test"]
        test = [rows[i] for i in indexes]
        y = [r["topic_label"] for r in test]
        vocabulary = CountVectorizer(stop_words="english", min_df=4, max_features=8000)
        vocabulary.fit([f'{row["title"]}. {row["text"]}' for row in train])
        fingerprint = hashlib.sha256(lock.read_bytes()).hexdigest()
        write_json(args.results / "index.json", {
            "fingerprint": fingerprint,
            "test": [{k: row[k] for k in ("document_id", "published_at", "topic_label")} for row in test],
            "train": [row["document_id"] for row in train],
        })
        for run in runs:
            test_seed(run, saved["selected"], x, vectors[indexes], train, test, y, vocabulary, cfg,
                      args.results, fingerprint)


if __name__ == "__main__":
    main()
