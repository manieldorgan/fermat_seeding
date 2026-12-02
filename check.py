"""Fixed-classifier check: rescore every saved seed set with one shared classifier.

In the sweep, each method assigned points to seeds in its own metric (random
used Euclidean). Here every method's seeds are scored with the same classifier,
nearest seed in Fermat p = 2 distance, so remaining differences between
methods are purely about seed quality.

Reads results/sweep.npz, writes results/fixed.npz (the sweep file is untouched).
"""

import numpy as np

from fermat_kmeanspp import (
    build_graph,
    distances_to_seeds,
    make_dataset,
    representation_cost,
    seed_accuracy,
)

sweep_datasets = ["unequal", "unequal_noise", "moons"]
methods = ["random", "euclidean", 1, 2, 4, 8]
budgets = [2, 4, 8, 16, 32]

k_nn = 10
seed = 0
n_runs = 50
p_fixed = 2


def metric_name(method):
    return method if isinstance(method, str) else f"p = {method}"


if __name__ == "__main__":
    fixed = {}

    with np.load("results/sweep.npz") as sweep:
        for kind in sweep_datasets:
            X, y = make_dataset(kind, seed=seed)
            G = build_graph(X, k=k_nn)[0].power(p_fixed)

            n_runs = sweep[f"seeds_{kind}_{methods[0]}_k{budgets[0]}"].shape[0]
            acc_fixed = np.zeros((len(methods), len(budgets), n_runs))

            for i, method in enumerate(methods):
                for j, k in enumerate(budgets):
                    seed_arr = sweep[f"seeds_{kind}_{method}_k{k}"]
                    for r, seeds in enumerate(seed_arr):
                        regions, _ = representation_cost(
                            distances_to_seeds(seeds, G=G)
                        )
                        acc_fixed[i, j, r] = seed_accuracy(regions, seeds, y)

            fixed[f"acc_fixed_{kind}"] = acc_fixed

            # sanity check: the p = 2 method already used this exact classifier
            i2 = methods.index(p_fixed)
            match = np.allclose(acc_fixed[i2], sweep[f"acc_{kind}"][i2])
            print(f"{kind}: p = {p_fixed} row matches the sweep: {match}")

            # side-by-side run means: own classifier vs fixed classifier
            own = sweep[f"acc_{kind}"].mean(axis=-1)
            shared = acc_fixed.mean(axis=-1)
            print(f"  k = {budgets}")
            for i, method in enumerate(methods):
                print(
                    f"  {metric_name(method):>9} | own: {np.round(own[i], 2)}"
                    f" | fixed p={p_fixed}: {np.round(shared[i], 2)}"
                )
            print()

    np.savez("results/fixed.npz", **fixed)
    print("Saved results/fixed.npz")
