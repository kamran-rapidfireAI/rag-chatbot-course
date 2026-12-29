"""The course's pictures, drawn from your own files.

    pip install matplotlib
    python extras/make_plots.py lengths            # how long the posts are
    python extras/make_plots.py map "a question"   # your chunks as a map, with a question dropped in
    python extras/make_plots.py scores practice first rerank top5   # your eval results side by side
    python extras/make_plots.py scores exam before after

Each command writes a PNG into data/. Run it from the project folder.
"""
import json
import sys
from math import sqrt

INK, DIM, SURFACE = "#e8e8f0", "#9a9ab4", "#1b1b2f"
BLUE, GOLD, QUIET = "#4a90d9", "#c08a1e", "#4b4b66"


def post_lengths():
    """Words in each post."""
    return [len(json.loads(line)["text"].split()) for line in open("data/posts.jsonl")]


def chunk_map(question):
    """A flat map of every chunk and the question: (points, question point, nearest chunks, texts)."""
    import numpy as np
    from langchain_huggingface import HuggingFaceEmbeddings
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    chunks = list(json.load(open("data/index.json")).values())
    vectors = np.array([chunk["vector"] for chunk in chunks])
    embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    asked = np.array(embedder.embed_query(question))
    nearest = np.argsort(-(vectors @ asked))[:15]
    # The map squeezes 384 numbers into 2, so it is a sketch: the search itself uses all 384.
    small = PCA(n_components=50, random_state=42).fit_transform(np.vstack([vectors, asked]))
    flat = TSNE(n_components=2, perplexity=40, init="pca", metric="cosine", random_state=42).fit_transform(small)
    flat = (flat - flat.min(axis=0)) / (flat.max(axis=0) - flat.min(axis=0))
    return flat[:-1], flat[-1], nearest, [chunk["text"] for chunk in chunks]


def score_table(name, labels):
    """Averages and 95% margins of saved evals, and what changed between neighbours."""
    runs = {label: json.load(open(f"data/{name}_{label}.json")) for label in labels}
    rows = []
    for label, results in runs.items():
        n = len(results)
        for metric in results[0]["scores"]:
            values = [result["scores"][metric] for result in results]
            mean = sum(values) / n
            spread = sqrt(sum((value - mean) ** 2 for value in values) / max(n - 1, 1))
            rows.append({"run": label, "metric": metric, "mean": mean, "margin": 1.96 * spread / sqrt(n)})
    changes = []
    for old, new in zip(labels, labels[1:]):
        pairs = [(a["scores"]["Accuracy"], b["scores"]["Accuracy"]) for a, b in zip(runs[old], runs[new])]
        changes.append({"from": old, "to": new, "fixed": pairs.count((0, 1)), "broken": pairs.count((1, 0))})
    return rows, changes


def axes(width, height):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
    figure, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#33334a")
    ax.tick_params(length=0)
    return figure, ax


def save(figure, name):
    figure.savefig(f"data/{name}.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"data/{name}.png")


def draw_lengths():
    lengths = post_lengths()
    figure, ax = axes(9, 4)
    ax.hist([min(n, 1000) for n in lengths], bins=range(0, 1051, 50), color=BLUE, rwidth=0.92)
    ax.set_title(f"{len(lengths):,} posts by length", loc="left")
    ax.set_xlabel("words in the post (the last bar is 1,000 and more)")
    save(figure, "lengths")


def draw_map(question):
    points, asked, nearest, _ = chunk_map(question)
    figure, ax = axes(9, 7)
    ax.scatter(points[:, 0], points[:, 1], s=3, color=QUIET, label=f"{len(points):,} chunks")
    ax.scatter(points[nearest, 0], points[nearest, 1], s=36, color=BLUE, edgecolors=SURFACE, label="the 15 nearest")
    ax.scatter(*asked, s=90, color=GOLD, edgecolors=SURFACE, label="the question")
    ax.set_title(question, loc="left")
    ax.set_axis_off()
    ax.legend(frameon=False, loc="lower left")
    save(figure, "map")


def draw_scores(name, labels):
    rows, changes = score_table(name, labels)
    metrics = list(dict.fromkeys(row["metric"] for row in rows))
    import matplotlib.pyplot as plt

    axes(1, 1)
    size = (1.6 * len(metrics) + 1.5, 0.45 * len(labels) + 1)
    figure, panels = plt.subplots(1, len(metrics), figsize=size, sharey=True, facecolor=SURFACE)
    for ax, metric in zip(panels, metrics):
        some = [row for row in rows if row["metric"] == metric]
        ax.set_facecolor(SURFACE)
        ax.barh([row["run"] for row in some], [row["mean"] for row in some], color=BLUE, height=0.5)
        for place, row in enumerate(some):
            ax.errorbar(row["mean"], place, xerr=row["margin"], ecolor=INK, elinewidth=1.5)
            ax.text(1.02, place, f"{row['mean']:.2f}", va="center", fontsize=10)
        ax.set_title(metric, fontsize=11, loc="left")
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
    panels[0].invert_yaxis()
    save(figure, f"scores_{name}")
    for row in rows:
        print(f"{row['run']:12} {row['metric']:10} {row['mean']:.3f} +/- {row['margin']:.3f}")
    for change in changes:
        print(f"{change['from']} -> {change['to']}: {change['fixed']} answers fixed, {change['broken']} broken")


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "lengths":
        draw_lengths()
    elif command == "map":
        draw_map(rest[0])
    elif command == "scores":
        draw_scores(rest[0], rest[1:])
    else:
        sys.exit(__doc__)
