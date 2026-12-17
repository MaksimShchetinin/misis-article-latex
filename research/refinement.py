"""Agglomeration over document microclusters with an optional description constraint."""
import numpy as np


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-12)


def hierarchy(x, initial, desc, threshold, cosine_floor, minimum):
    """Return feasible cuts at every reached size and a log of executed merges."""
    ids = np.unique(initial)
    sizes = {k: int((initial == k).sum()) for k in ids}
    means = {k: x[initial == k].mean(axis=0) for k in ids}
    features = unit(desc) if desc is not None else None
    sim = features @ features.T if features is not None else None
    working = {k: [k] for k in ids}
    cuts = {len(ids): initial.copy()}
    merges = []
    while len(working) > minimum:
        eligible = []
        keys = sorted(working)
        for offset, left in enumerate(keys):
            for right in keys[offset + 1:]:
                cosine = float(unit(means[left]) @ unit(means[right]))
                if cosine < cosine_floor:
                    continue
                semantic = None
                if sim is not None:
                    # Complete-link constraint prevents a transitive chain from joining incompatible original topics.
                    semantic = float(sim[np.ix_(working[left], working[right])].min())
                    if semantic < threshold:
                        continue
                # Ward's exact increment of squared dispersion per document of the union.
                n, m = sizes[left], sizes[right]
                cost = n * m / (n + m) ** 2 * float(np.square(means[left] - means[right]).sum())
                eligible.append((cost, left, right, cosine, semantic))
        if not eligible:
            break
        cost, left, right, cosine, semantic = min(eligible)
        n, m = sizes[left], sizes[right]
        means[left] = (n * means[left] + m * means[right]) / (n + m)
        sizes[left] = n + m
        parents = [[int(member) for member in working[key]] for key in (left, right)]
        working[left].extend(working.pop(right))
        cut = initial.copy()
        for key, members in working.items():
            cut[np.isin(initial, members)] = key
        cuts[len(working)] = cut
        merges.append({"topics": len(working), "parents": parents, "ward_cost": cost,
                       "center_cosine": cosine, "description_minimum": semantic})
    return cuts, merges


def assign(x, groups, new):
    ids = np.unique(groups)
    centers = unit(np.asarray([x[groups == key].mean(axis=0) for key in ids]))
    return ids[(new @ centers.T).argmax(axis=1)]
