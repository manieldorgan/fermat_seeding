import matplotlib.pyplot as plt
import numpy as np

kinds = ["unequal", "unequal_noise", "moons"]
colors = {
    "random": "gray",
    "euclidean": "black",
    "1": "C0",
    "2": "C1",
    "4": "C2",
    "8": "C3",
}


def method_label(method):
    """Display name for a method: "euclidean", "random" or "fermat p = <p>"."""
    return (
        method if method in ("euclidean", "random") else f"fermat p = {method}"
    )


with np.load("results/sweep.npz") as file:
    methods = list(file["methods"])
    budgets = file["budgets"]
    stats = {}
    for kind in kinds:
        acc = file[f"acc_{kind}"]
        # seeds and acc are placeholders for future fixed classifier check
        stats[kind] = (acc.mean(axis=-1), acc.std(axis=-1), "seeds", "acc")


fig, axes = plt.subplots(1, 3, figsize=(10, 4))
n_runs = acc.shape[-1]

for kind, ax in zip(kinds, axes):
    means, stds = tuple(stats[kind][:2])
    for m, mean, std in zip(methods, means, stds):
        (line,) = ax.plot(
            budgets, mean, color=colors[m], marker="o", label=method_label(m)
        )
        # standard error
        ste = std / np.sqrt(n_runs)
        ax.fill_between(
            budgets, mean - ste, mean + ste, color=colors[m], alpha=0.2
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels(budgets)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of seeds k")
    ax.set_title(kind)

    if kind == "unequal_noise":
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)

axes[0].set_ylabel("1-nearest-seed accuracy")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/figure1.png", dpi=150, bbox_inches="tight")
plt.show()
