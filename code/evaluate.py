"""Train and compare the models, then evaluate them on held-out data.

Usage:
  python evaluate.py --train feats/trashnet.npz [--test feats/myphotos.npz] --out results/

Protocol
  1. TrashNet is split 80/20 (stratified, fixed seed).
  2. Hyperparameters of every model are chosen by 5-fold CV on the 80% split.
  3. The tuned models are scored on the 20% TrashNet test split (in-domain).
  4. If --test is given (our own phone photos), each model is refit on all of
     TrashNet and scored on those photos (the real, out-of-domain evaluation).
For each evaluation set we report accuracy with a 95% bootstrap CI, a
confusion matrix, per-class recall, and pairwise exact McNemar tests between
models (Holm-corrected).
"""
import argparse
import itertools
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CLASSES

SEED = 0

# name -> (feature key, estimator, param grid)
MODELS = {
    "Raw pixels + KNN (baseline)": (
        "raw",
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15]},
    ),
    "Raw pixels + PCA + SVM": (
        "raw",
        make_pipeline(StandardScaler(), PCA(random_state=SEED), SVC()),
        {"pca__n_components": [50, 100, 200], "svc__C": [1, 10, 100]},
    ),
    "ResNet50 feats + KNN": (
        "resnet",
        make_pipeline(StandardScaler(), KNeighborsClassifier(metric="cosine")),
        {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15]},
    ),
    "ResNet50 feats + SVM": (
        "resnet",
        make_pipeline(StandardScaler(), SVC()),
        {"svc__kernel": ["linear", "rbf"], "svc__C": [0.1, 1, 10]},
    ),
    "MobileNetV2 feats + SVM": (
        "mobile",
        make_pipeline(StandardScaler(), SVC()),
        {"svc__kernel": ["linear", "rbf"], "svc__C": [0.1, 1, 10]},
    ),
    "ResNet50 feats + LogReg": (
        "resnet",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        {"logisticregression__C": [0.01, 0.1, 1]},
    ),
}


def bootstrap_ci(correct, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return np.percentile(accs, [2.5, 97.5])


def item_bootstrap_ci(correct, groups, n_boot=10000, seed=SEED):
    """Bootstrap over physical items, not photos: our photos come in groups
    (several shots of the same object), which are not independent samples."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    per_item = [correct[groups == g] for g in uniq]
    accs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        accs.append(np.concatenate([per_item[i] for i in pick]).mean())
    return np.percentile(accs, [2.5, 97.5])


def item_id(path):
    """'.../metal_dietcoke_2.jpg' -> 'metal_dietcoke' (one physical object)."""
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    return stem.rsplit("_", 1)[0] if stem.rsplit("_", 1)[-1].isdigit() else stem


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test: only items where exactly one model is right matter."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, p


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def plot_confusions(cms, title, path):
    n = len(cms)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4 * rows))
    for ax, (name, cm) in zip(np.ravel(axes), cms.items()):
        ax.imshow(cm, cmap="Blues")
        for i, j in itertools.product(range(len(CLASSES)), repeat=2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name, fontsize=9)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy(summary, path):
    sets = list(summary)
    names = list(MODELS)
    width = 0.8 / len(sets)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, s in enumerate(sets):
        acc = np.array([summary[s][n]["accuracy"] for n in names])
        lo = np.array([summary[s][n]["ci95"][0] for n in names])
        hi = np.array([summary[s][n]["ci95"][1] for n in names])
        x = np.arange(len(names)) + (k - (len(sets) - 1) / 2) * width
        ax.bar(x, acc, width, label=s, yerr=[acc - lo, hi - acc], capsize=3)
    ax.axhline(0.8, ls="--", c="gray", lw=1, label="80% target")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_set(set_name, preds, y, paths, out):
    res, cms = {}, {}
    groups = np.array([item_id(p) for p in paths])
    grouped = len(np.unique(groups)) < len(groups)
    correct = {n: preds[n] == y for n in preds}
    for n, p in preds.items():
        cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
        cms[n] = cm
        res[n] = {
            "accuracy": float(accuracy_score(y, p)),
            "ci95": [float(v) for v in bootstrap_ci(correct[n])],
            **({"ci95_item": [float(v) for v in item_bootstrap_ci(correct[n], groups)]}
               if grouped else {}),
            "per_class_recall": {c: float(cm[i, i] / max(cm[i].sum(), 1))
                                 for i, c in enumerate(CLASSES)},
            "confusion_matrix": cm.tolist(),
        }
    pairs = list(itertools.combinations(preds, 2))
    tests = [mcnemar_exact(correct[a], correct[b]) for a, b in pairs]
    adj = holm(np.array([t[2] for t in tests]))
    mc = [{"A": a, "B": b, "only_A_right": t[0], "only_B_right": t[1],
           "p": t[2], "p_holm": float(adj[i])}
          for i, ((a, b), t) in enumerate(zip(pairs, tests))]

    slug = set_name.lower().replace(" ", "_")
    plot_confusions(cms, f"Confusion matrices: {set_name} (n={len(y)})",
                    os.path.join(out, f"confusion_{slug}.png"))
    # every mistake of every model, so we can look at failure cases
    with open(os.path.join(out, f"mistakes_{slug}.csv"), "w") as f:
        f.write("model,path,true,pred\n")
        for n, p in preds.items():
            for i in np.where(p != y)[0]:
                f.write(f'"{n}",{paths[i]},{CLASSES[y[i]]},{CLASSES[p[i]]}\n')

    print(f"\n=== {set_name}: n={len(y)} ===")
    for n, r in res.items():
        extra = (f"  item-level CI=[{r['ci95_item'][0]:.3f},{r['ci95_item'][1]:.3f}]"
                 if "ci95_item" in r else "")
        print(f"{n:30s} acc={r['accuracy']:.3f}  95%CI=[{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]{extra}")
    print("McNemar (Holm-adjusted p < 0.05 marked *):")
    for m in mc:
        star = "*" if m["p_holm"] < 0.05 else " "
        print(f" {star} {m['A']} vs {m['B']}: {m['only_A_right']}/{m['only_B_right']} "
              f"p={m['p']:.2g} p_holm={m['p_holm']:.2g}")
    return res, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D = np.load(args.train)
    y = D["y"]
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                      stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    tuned, cv_scores = {}, {}
    for name, (feat, est, grid) in MODELS.items():
        gs = GridSearchCV(est, grid, cv=cv, n_jobs=-1)
        gs.fit(D[feat][idx_tr], y[idx_tr])
        tuned[name] = gs.best_estimator_
        cv_scores[name] = {"cv_acc": float(gs.best_score_), "best_params": gs.best_params_}
        print(f"{name:30s} CV acc={gs.best_score_:.3f}  {gs.best_params_}")

    summary, tests = {}, {}
    preds = {n: m.predict(D[MODELS[n][0]][idx_te]) for n, m in tuned.items()}
    summary["TrashNet test"], tests["TrashNet test"] = evaluate_set(
        "TrashNet test", preds, y[idx_te], D["paths"][idx_te], args.out)

    if args.test:
        T = np.load(args.test)
        preds = {}
        for n, m in tuned.items():
            feat = MODELS[n][0]
            preds[n] = clone(m).fit(D[feat], y).predict(T[feat])
        summary["My photos"], tests["My photos"] = evaluate_set(
            "My photos", preds, T["y"], T["paths"], args.out)

    plot_accuracy(summary, os.path.join(args.out, "accuracy.png"))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"cv": cv_scores, "eval": summary, "mcnemar": tests}, f, indent=1)
    print("\nsaved to", args.out)


if __name__ == "__main__":
    main()
