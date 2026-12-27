# Iris Classification with KNN

DecodeLabs Artificial Intelligence internship — **Project 2: Data Classification Using AI**.

The goal here is straightforward: build a supervised classification pipeline on the classic Iris dataset using K-Nearest Neighbors (`KNeighborsClassifier`), evaluate it properly with confusion matrix and precision/recall/F1 metrics, and compare it against a couple of simple baselines.

## Files

- `train_and_evaluate.py` — loads the data, saves a CSV copy, prints dataset checks, runs an 80/20 split, tunes `K` with 5-fold cross-validation, evaluates on the test set, compares baselines, saves charts and the fitted pipeline.
- `predict_sample.py` — loads the saved pipeline and predicts the species (plus neighbor vote percentages) for a new flower measurement.
- `data/iris.csv` — local copy of `sklearn.datasets.load_iris()` written when the script runs.
- `outputs/` — generated charts and `metrics.json`.
- `requirements.txt` — Python dependencies.

## Running it

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python train_and_evaluate.py
```

To classify a custom sample afterward:

```bash
python predict_sample.py --sepal-length 6.1 --sepal-width 2.9 --petal-length 4.7 --petal-width 1.4
```

You can also run `python predict_sample.py` with no flags and enter the four values interactively.

## Dataset & Preprocessing

- 150 samples, 4 numeric features (`sepal length`, `sepal width`, `petal length`, `petal width` in cm), 3 balanced classes (50 each of *setosa*, *versicolor*, *virginica*).
- No missing values; `sklearn`'s copy has 1 duplicate row (`features + label`). I left it in to match the standard benchmark.
- Split 80/20 (`120` train / `30` test) with shuffling, stratification, and `random_state=42`.
- `StandardScaler` is fit **only** on the training split (and inside each fold during cross-validation) so test statistics don't leak into scaling. After scaling, the training features have mean `0.0` and std `1.0`.

![Feature distributions](outputs/feature_distributions.png)

![Sepal vs Petal scatter](outputs/pair_scatter.png)

*Setosa* sits completely apart on petal measurements. Most of the overlap is between *versicolor* and *virginica*.

## Tuning K

I tested `K` from 1 to 25 using 5-fold stratified cross-validation on the training split only, instead of tuning against the test set. Low `K` memorizes the training points (training accuracy hits `1.00` at `K=1`), while larger `K` starts smoothing over class boundaries and drops CV accuracy after `K=13`.

![K tuning curve](outputs/k_tuning.png)

`K=3` gave the best mean 5-fold CV accuracy for scaled KNN (`0.9667`).

## Results (Held-Out Test Set)

Final model: `StandardScaler` + `KNeighborsClassifier(n_neighbors=3)`.

| Metric | Score |
| --- | --- |
| Accuracy | 0.9333 (28 / 30) |
| Macro Precision | 0.9444 |
| Macro Recall | 0.9333 |
| Macro F1 | 0.9327 |

Per-class breakdown:

| Species | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| setosa | 1.0000 | 1.0000 | 1.0000 | 10 |
| versicolor | 0.8333 | 1.0000 | 0.9091 | 10 |
| virginica | 1.0000 | 0.8000 | 0.8889 | 10 |

![Confusion matrix](outputs/confusion_matrix.png)

Both errors were borderline *virginica* flowers predicted as *versicolor*:

| Row | Sepal L | Sepal W | Petal L | Petal W | Actual | Predicted |
| --- | --- | --- | --- | --- | --- | --- |
| 138 | 6.0 | 3.0 | 4.8 | 1.8 | virginica | versicolor |
| 134 | 6.1 | 2.6 | 5.6 | 1.4 | virginica | versicolor |

Even though Iris is balanced, checking per-class precision/recall and the confusion matrix is still useful — it shows immediately that *setosa* isn't the problem and all confusion sits on the *versicolor*/*virginica* boundary. On imbalanced datasets, accuracy alone can hide a completely broken minority class.

![2D decision regions](outputs/decision_boundary.png)

*Note: the decision region plot is a 2D projection trained on petal length and petal width only. The evaluated model uses all 4 features.*

## Comparison with Other Baselines

Same 80/20 split and 5-fold CV setup:

| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1 |
| --- | --- | --- | --- |
| KNN (K=3, unscaled) | 0.9583 | 1.0000 | 1.0000 |
| KNN (K=3, scaled) | 0.9667 | 0.9333 | 0.9327 |
| Logistic Regression | 0.9583 | 0.9333 | 0.9333 |
| Decision Tree (`max_depth=4`) | 0.9417 | 0.9333 | 0.9333 |

Worth noting: on this specific 30-row test split, unscaled KNN happened to get both borderline rows right (`30/30`), even though scaled KNN beat it in 5-fold CV (`0.9667` vs `0.9583`). With only 30 test samples, each row moves accuracy by 3.3%, so CV is a better guide than one split. Scaling gives `sepal width` (smaller raw range, std `0.44` vs petal length std `1.77`) equal weight in distance calculations, which is usually what you want in KNN, though on Iris the sepal features are noisier than the petal features.

## Next Steps

- Try repeated k-fold CV or nested CV to get a tighter estimate of variance on small datasets.
- Test feature weighting or distance-weighted neighbors (`weights="distance"`).
- Move on to image classification (CNNs) in the next project.
