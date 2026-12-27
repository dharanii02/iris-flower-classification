from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "iris.csv"
OUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "models" / "iris_knn.joblib"

COLORS = ["#2b6cb0", "#c05621", "#2f855a"]
SEED = 42


def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        df.to_csv(DATA_PATH, index=False)

    feature_cols = list(iris.feature_names)
    class_names = list(iris.target_names)
    return df, feature_cols, class_names


def inspect_data(df, feature_cols, class_names):
    print("=== Dataset Overview ===")
    print(f"Shape: {df.shape[0]} rows, {len(feature_cols)} features")
    print(f"Missing values: {int(df[feature_cols].isna().sum().sum())}")
    print(f"Duplicate rows (features + label): {int(df.duplicated().sum())}")
    print("\nClass counts:")
    print(df["species"].value_counts().reindex(class_names).to_string())
    print("\nFeature summary:")
    print(df[feature_cols].describe().round(2).to_string())
    print()


def plot_distributions(df, feature_cols, class_names):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8))
    for ax, col in zip(axes.flat, feature_cols):
        for cls, color in zip(class_names, COLORS):
            vals = df.loc[df["species"] == cls, col]
            ax.hist(vals, bins=14, alpha=0.55, label=cls, color=color, edgecolor="white")
        ax.set_title(col.replace(" (cm)", ""), fontsize=11)
        ax.set_xlabel("cm")
        ax.set_ylabel("count")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Iris Feature Distributions by Species", fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pair_scatter(df, class_names):
    pairs = [
        ("sepal length (cm)", "sepal width (cm)", "Sepal Dimensions"),
        ("petal length (cm)", "petal width (cm)", "Petal Dimensions"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, (xcol, ycol, title) in zip(axes, pairs):
        for cls, color in zip(class_names, COLORS):
            part = df[df["species"] == cls]
            ax.scatter(
                part[xcol],
                part[ycol],
                label=cls,
                color=color,
                s=38,
                alpha=0.82,
                edgecolors="white",
                linewidths=0.4,
            )
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_title(title)
        ax.grid(linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle("Class Separation: Sepal vs Petal Measurements", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pair_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def tune_k(X_train, y_train, k_values):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_scores = []
    cv_scaled = []
    cv_scaled_std = []
    cv_unscaled = []

    for k in k_values:
        # fit scaler inside each fold so validation rows never leak into scaling stats
        scaled_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k)),
        ])
        raw_knn = KNeighborsClassifier(n_neighbors=k)

        scores_s = cross_val_score(scaled_pipe, X_train, y_train, cv=cv, scoring="accuracy")
        scores_r = cross_val_score(raw_knn, X_train, y_train, cv=cv, scoring="accuracy")

        scaled_pipe.fit(X_train, y_train)
        train_scores.append(scaled_pipe.score(X_train, y_train))
        cv_scaled.append(scores_s.mean())
        cv_scaled_std.append(scores_s.std())
        cv_unscaled.append(scores_r.mean())

    # pick highest CV score; on ties prefer odd k first, then smaller k
    ranked = sorted(
        zip(k_values, cv_scaled),
        key=lambda item: (-round(item[1], 6), item[0] % 2 == 0, item[0]),
    )
    best_k, best_cv = ranked[0]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    cv_arr = np.array(cv_scaled)
    std_arr = np.array(cv_scaled_std)

    ax.plot(k_values, train_scores, marker="o", markersize=4, linestyle="--",
            color="#718096", label="Train accuracy (scaled)")
    ax.plot(k_values, cv_scaled, marker="o", markersize=5,
            color="#2b6cb0", label="5-fold CV accuracy (scaled)")
    ax.fill_between(k_values, cv_arr - std_arr, np.minimum(cv_arr + std_arr, 1.0),
                    color="#2b6cb0", alpha=0.12)
    ax.plot(k_values, cv_unscaled, marker="s", markersize=4,
            color="#c05621", alpha=0.85, label="5-fold CV accuracy (unscaled)")

    ax.axvline(best_k, color="#2f855a", linestyle=":", linewidth=1.6,
               label=f"Selected K = {best_k} ({best_cv:.3f})")
    ax.set_xticks(list(k_values))
    ax.set_ylim(0.86, 1.02)
    ax.set_xlabel("Number of neighbors (K)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Choosing K with 5-Fold Cross-Validation (Training Split)")
    ax.grid(linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "k_tuning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return best_k, best_cv, cv_scaled, cv_unscaled


def plot_confusion_matrix(cm, class_names, best_k):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"Confusion Matrix (KNN, K={best_k})")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#1a202c"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_decision_boundary_2d(X_train, X_test, y_train, y_test, class_names, best_k):
    # 2D projection on petal features just for intuition; full model uses all 4 features
    cols = ["petal length (cm)", "petal width (cm)"]
    scaler_2d = StandardScaler()
    Xtr = scaler_2d.fit_transform(X_train[cols])
    Xte = scaler_2d.transform(X_test[cols])

    knn_2d = KNeighborsClassifier(n_neighbors=best_k)
    knn_2d.fit(Xtr, y_train)

    x_min, x_max = Xtr[:, 0].min() - 0.6, Xtr[:, 0].max() + 0.6
    y_min, y_max = Xtr[:, 1].min() - 0.6, Xtr[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=COLORS, alpha=0.16)

    for idx, (cls, color) in enumerate(zip(class_names, COLORS)):
        tr_mask = y_train == idx
        te_mask = y_test == idx
        ax.scatter(Xtr[tr_mask, 0], Xtr[tr_mask, 1], color=color, s=30,
                   alpha=0.55, label=f"{cls} (train)")
        ax.scatter(Xte[te_mask, 0], Xte[te_mask, 1], color=color, s=75,
                   marker="^", edgecolors="#1a202c", linewidths=0.7, label=f"{cls} (test)")

    ax.set_xlabel("Petal length (standardized)")
    ax.set_ylabel("Petal width (standardized)")
    ax.set_title(f"KNN Decision Regions (2D Petal Projection, K={best_k})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "decision_boundary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_models(X_train, X_test, y_train, y_test, best_k):
    candidates = {
        f"KNN (K={best_k}, unscaled)": KNeighborsClassifier(n_neighbors=best_k),
        f"KNN (K={best_k}, scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=best_k)),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=SEED)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidates.items():
        cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rows.append({
            "model": name,
            "cv_accuracy": round(float(cv_acc), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        })

    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, feature_cols, class_names = load_data()
    inspect_data(df, feature_cols, class_names)

    plot_distributions(df, feature_cols, class_names)
    plot_pair_scatter(df, class_names)

    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=SEED
    )
    print(f"Split: {len(X_train)} train / {len(X_test)} test (80/20, shuffled, stratified)\n")

    # fit scaler only on training data so test statistics don't leak
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("=== Scaling Check (Train Split) ===")
    print("Mean after scaling:", np.round(X_train_scaled.mean(axis=0), 4).tolist())
    print("Std after scaling: ", np.round(X_train_scaled.std(axis=0), 4).tolist())
    print()

    k_values = range(1, 26)
    best_k, best_cv, _, _ = tune_k(X_train, y_train, k_values)
    print(f"Best K from 5-fold CV (scaled): K={best_k} (mean CV accuracy={best_cv:.4f})\n")

    # Standard scikit-learn workflow: instantiate -> fit -> predict
    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro")
    rec_macro = recall_score(y_test, y_pred, average="macro")
    f1_macro = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred)

    print("=== Held-Out Test Evaluation ===")
    print(f"Accuracy:        {acc:.4f} ({int((y_pred == y_test).sum())}/{len(y_test)})")
    print(f"Precision (mac): {prec_macro:.4f}")
    print(f"Recall (mac):    {rec_macro:.4f}")
    print(f"F1 Score (mac):  {f1_macro:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())
    print()

    errors = X_test.copy()
    errors["actual"] = [class_names[i] for i in y_test]
    errors["predicted"] = [class_names[i] for i in y_pred]
    misclassified = errors[errors["actual"] != errors["predicted"]]
    print(f"Misclassified test samples ({len(misclassified)}):")
    if len(misclassified) == 0:
        print("None")
    else:
        print(misclassified.to_string())
    print()

    plot_confusion_matrix(cm, class_names, best_k)
    plot_decision_boundary_2d(X_train, X_test, y_train, y_test, class_names, best_k)

    comparison = compare_models(X_train, X_test, y_train, y_test, best_k)
    print("=== Model Comparison (Same 80/20 Split) ===")
    print(comparison.to_string(index=False))
    print()

    # Save full preprocessing + model pipeline for predict_sample.py
    artifact = Pipeline([("scaler", scaler), ("knn", knn)])
    joblib.dump({"pipeline": artifact, "feature_names": feature_cols, "class_names": class_names}, MODEL_PATH)

    # Sanity-check on a few hand-picked unseen measurements
    samples = pd.DataFrame(
        [
            [5.0, 3.4, 1.5, 0.2],  # typical setosa
            [6.0, 2.9, 4.5, 1.5],  # typical versicolor
            [6.7, 3.1, 5.6, 2.4],  # typical virginica
            [6.0, 2.7, 5.0, 1.6],  # near versicolor/virginica boundary
        ],
        columns=feature_cols,
    )
    preds = artifact.predict(samples)
    probs = artifact.predict_proba(samples)
    print("=== Sample Predictions on New Inputs ===")
    for i, row in samples.iterrows():
        label = class_names[preds[i]]
        conf = probs[i][preds[i]]
        vals = ", ".join(f"{v:.1f}" for v in row.values)
        print(f"  [{vals}] -> {label} ({conf:.0%} of neighbors)")

    summary = {
        "best_k": int(best_k),
        "cv_accuracy_scaled": round(float(best_cv), 4),
        "test_accuracy": round(float(acc), 4),
        "test_correct": int((y_pred == y_test).sum()),
        "test_total": int(len(y_test)),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "confusion_matrix": cm.tolist(),
        "comparison": comparison.to_dict(orient="records"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved plots to {OUT_DIR} and model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
