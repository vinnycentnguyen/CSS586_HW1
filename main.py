import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize


# scaler + MLP
def make_pipeline(**mlp_params):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(random_state=1, early_stopping=True,
                              max_iter=200, **mlp_params)),
    ])


# loss + validation accuracy
def plot_training(mlp, title):
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(mlp.loss_curve_, color="tab:blue", label="training loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(mlp.validation_scores_, color="tab:orange", label="validation accuracy")
    ax2.set_ylabel("accuracy", color="tab:orange")
    plt.title(title)
    plt.show()


def plot_confusion(y_true, y_pred, title):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title(title)
    plt.show()


# one-vs-rest ROC
def plot_roc(y_true_bin, y_proba, classes, title):
    _, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, label=f"class {c} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    plt.show()

def evaluate(model, name, X_te, y_te, y_te_bin, classes, train_time):
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average="macro")
    auc_macro = roc_auc_score(y_te_bin, y_proba, average="macro", multi_class="ovr")
    print(f"{name}: train {train_time:.2f}s | acc {acc:.4f} | F1 {f1:.4f} | AUC {auc_macro:.4f}")
    plot_training(model.named_steps["mlp"], f"{name} — loss & val acc")
    plot_confusion(y_te, y_pred, f"{name} — confusion matrix")
    plot_roc(y_te_bin, y_proba, classes, f"{name} — ROC (one-vs-rest)")
    return {"name": name, "train_time": train_time, "accuracy": acc,
            "f1_macro": f1, "auc_macro": auc_macro}


# train one config and time it
def run_config(name, params, X_tr, y_tr, X_te, y_te, y_te_bin, classes):
    print(f"\n=== {name} ===")
    model = make_pipeline(**params)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    return evaluate(model, name, X_te, y_te, y_te_bin, classes, time.time() - t0)


# load USPS
mat = scipy.io.loadmat("USPS_all.mat")
X = mat["fea"]
y = mat["gnd"].ravel()
y = np.where(y == 10, 0, y)

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1
)
classes = np.unique(y)
y_test_bin = label_binarize(y_test, classes=classes)


# grid search
grid = GridSearchCV(
    make_pipeline(),
    {
        "mlp__hidden_layer_sizes": [(100,), (128, 64), (128, 64, 32)],
        "mlp__activation": ["relu", "tanh", "logistic"],
        "mlp__learning_rate_init": [1e-3, 1e-2],
        "mlp__alpha": [1e-4, 1e-3],
        "mlp__batch_size": [64, 256],
    },
    cv=5, scoring="f1_macro", verbose=1, n_jobs=-1,
)
t0 = time.time()
grid.fit(X_train, y_train)
grid_time = time.time() - t0
print("Best score:", grid.best_score_)
print("Best params:", grid.best_params_)
print("Test score:", grid.score(X_test, y_test))

results = []
results.append(evaluate(grid.best_estimator_, "grid_best", X_test, y_test,
                        y_test_bin, classes, grid_time))


# 3 configs to experiment
configs = {
    "shallow": dict(
        hidden_layer_sizes=(64,),
        activation="logistic",
        solver="adam",
        learning_rate_init=1e-2,
        alpha=1e-4,
        batch_size=256,
    ),
    "medium": dict(
        hidden_layer_sizes=(128, 64),
        activation="tanh",
        solver="adam",
        learning_rate_init=1e-3,
        alpha=1e-4,
        batch_size=128,
    ),
    "deep": dict(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        alpha=1e-3,
        batch_size=64,
    ),
}

for name, params in configs.items():
    results.append(run_config(name, params, X_train, y_train,
                              X_test, y_test, y_test_bin, classes))

# summary table + winner
print("\n=== summary ===")
print(f"{'name':<12} {'train_s':>8} {'acc':>8} {'F1':>8} {'AUC':>8}")
for r in results:
    print(f"{r['name']:<12} {r['train_time']:>8.2f} {r['accuracy']:>8.4f} "
          f"{r['f1_macro']:>8.4f} {r['auc_macro']:>8.4f}")
best = max(results, key=lambda r: r["f1_macro"])
print(f"\nbest by F1 (macro): {best['name']} — F1 {best['f1_macro']:.4f}, "
      f"acc {best['accuracy']:.4f}, AUC {best['auc_macro']:.4f}, "
      f"trained in {best['train_time']:.2f}s")
