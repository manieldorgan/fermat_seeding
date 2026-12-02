import os

import numpy as np

from fermat_kmeanspp import (
    build_graph,
    distances_to_seeds,
    get_seeds,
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

if __name__ == "__main__":
    kinds = list(dict.fromkeys(sweep_datasets))
    datasets = {kind: make_dataset(kind, seed=seed) for kind in kinds}

    graphs = {}
    for kind, (X, y) in datasets.items():
        G, _, _ = build_graph(X, k=k_nn)
        graphs[kind] = {p: G.power(p) for p in methods if isinstance(p, int)}

    # Fermat methods are scored in their own metric.
    # Random and Euclidean seeds use Euclidean nearest-seed.
    results = {}
    for kind, (X, y) in datasets.items():
        acc_arr = np.zeros((len(methods), len(budgets), n_runs))
        costs_arr = acc_arr.copy()
        noise_arr = acc_arr.copy()

        for i, method in enumerate(methods):  # i
            G = graphs[kind][method] if isinstance(method, int) else None
            for j, k in enumerate(budgets):  # j
                seed_arr = np.zeros((n_runs, k), dtype=np.int64)
                for run in range(n_runs):  # r
                    seeds = get_seeds(method, X, G, k, run)
                    seed_arr[run] = seeds
                    regions, costs_arr[i, j, run] = representation_cost(
                        distances_to_seeds(seeds, X, G)
                    )
                    acc_arr[i, j, run] = seed_accuracy(regions, seeds, y)
                    noise_arr[i, j, run] = (y[seeds] == -1).sum()
                results[f"seeds_{kind}_{method}_k{k}"] = seed_arr

        results[f"acc_{kind}"] = acc_arr
        results[f"cost_{kind}"] = costs_arr
        results[f"noise_{kind}"] = noise_arr

    os.makedirs("results", exist_ok=True)
    np.savez(
        "results/sweep.npz",
        **results,
        methods=np.array([str(m) for m in methods]),
        budgets=np.array(budgets),
    )
