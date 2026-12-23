"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 : Training
=============================================================================

CONTEXTE MÉTIER
----------------
On veut prédire si un joueur NBA débutant va durer >= 5 ans en NBA
(TARGET_5Yrs = 1) à partir de ses statistiques de rookie, pour conseiller
des INVESTISSEURS qui veulent capitaliser sur un futur talent.

=> Ce point est important pour le choix de la métrique (voir section 4).
   Un FAUX POSITIF (on dit "investis", le joueur ne dure pas 5 ans) coûte
   de l'argent réel à l'investisseur. Un FAUX NÉGATIF (on dit "ne pas
   investir", le joueur aurait duré 5 ans) est une opportunité manquée,
   mais ne fait perdre aucun capital. Le coût des deux types d'erreurs
   n'est donc PAS symétrique, contrairement à ce que suppose une simple
   optimisation du recall.
"""


import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.metrics import (confusion_matrix, recall_score, precision_score, f1_score, fbeta_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def tune_svc(X, y, kernel, param_grid, cv=5):
    grid = GridSearchCV(
        SVC(kernel=kernel, probability=True, random_state=50),
        param_grid,
        scoring="average_precision",  # cohérent avec le choix de métrique déjà justifié
        cv=cv,
    )
    grid.fit(X, y)
    return grid.best_estimator_, grid.best_params_



# =============================================================================
# 1. CHARGEMENT ET NETTOYAGE DES DONNÉES
# =============================================================================

def load_data(path="nba_logreg.csv"):
    df = pd.read_csv(path)

    names = df["Name"].values.tolist()
    labels = df["TARGET_5Yrs"].values.astype(int)
    feature_names = df.drop(["TARGET_5Yrs", "Name"], axis=1).columns.values
    X_raw = df.drop(["TARGET_5Yrs", "Name"], axis=1).values.astype(float)

    X_raw[np.isnan(X_raw)] = 0.0

    return X_raw, labels, feature_names, names


def score_classifier(X, y, classifier, n_splits=5, beta=0.5, random_state=50):
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    confusion_mat = np.zeros((2, 2))
    metrics = {"recall": [], "precision": [], "f1": [], "fbeta": [],
               "roc_auc": [], "avg_precision": []}

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)

        if hasattr(classifier, "predict_proba"):
            y_score = classifier.predict_proba(X_test)[:, 1]
        else:
            y_score = classifier.decision_function(X_test)

        confusion_mat += confusion_matrix(y_test, y_pred)
        metrics["recall"].append(recall_score(y_test, y_pred))
        metrics["precision"].append(precision_score(y_test, y_pred))
        metrics["f1"].append(f1_score(y_test, y_pred))
        metrics["fbeta"].append(fbeta_score(y_test, y_pred, beta=beta))
        metrics["roc_auc"].append(roc_auc_score(y_test, y_score))
        metrics["avg_precision"].append(average_precision_score(y_test, y_score))

    summary = {k: np.mean(v) for k, v in metrics.items()}
    summary["confusion_matrix"] = confusion_mat
    return summary


def print_summary(name, summary):
    print(f"\n--- {name} ---")
    print(summary["confusion_matrix"])
    print(f"Recall        : {summary['recall']:.3f}")
    print(f"Precision     : {summary['precision']:.3f}")
    print(f"F1            : {summary['f1']:.3f}")
    print(f"F0.5 (beta=.5): {summary['fbeta']:.3f}")
    print(f"ROC-AUC       : {summary['roc_auc']:.3f}")
    print(f"Avg Precision : {summary['avg_precision']:.3f}")


def plot_precision_recall_curves(models, X_test, y_test, save_path=None):
    plt.figure(figsize=(7, 6))
    baseline = np.mean(y_test)
    plt.axhline(baseline, linestyle="--", color="gray",
                label=f"Baseline (prédit toujours 1) = {baseline:.2f}")

    for name, clf in models.items():
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test)[:, 1]
        else:
            y_score = clf.decision_function(X_test)
        precision, recall, _ = precision_recall_curve(y_test, y_score)
        ap = average_precision_score(y_test, y_score)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Courbes Precision-Recall")
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_roc_curves(models, X_test, y_test, save_path=None):
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hasard (AUC=0.5)")

    for name, clf in models.items():
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test)[:, 1]
        else:
            y_score = clf.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc = roc_auc_score(y_test, y_score)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbes ROC")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_threshold_tradeoff(clf, X_test, y_test, save_path=None):
    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test)[:, 1]
    else:
        y_score = clf.decision_function(X_test)

    precision, recall, thresholds = precision_recall_curve(y_test, y_score)

    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, precision[:-1], label="Precision")
    plt.plot(thresholds, recall[:-1], label="Recall")
    plt.xlabel("Seuil de décision t")
    plt.ylabel("Score")
    plt.title("Precision / Recall en fonction du seuil")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":

    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    X_raw, y, feature_names, names = load_data("nba_logreg.csv")

    X = StandardScaler().fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=50)

    # IMPORTANT : le tuning des hyperparamètres SVC se fait UNIQUEMENT sur
    # X_train/y_train, jamais sur le dataset complet. Sinon le choix de C
    # (et gamma/degree) aurait indirectement "vu" les données qui servent
    # ensuite à l'évaluation (X_test, et les folds de score_classifier) ->
    # fuite de données qui rendrait les scores optimistes.
    best_svc_linear, params_linear = tune_svc(X_train, y_train, "linear", {"C": [0.01, 0.1, 1, 10]})
    best_svc_rbf, params_rbf = tune_svc(X_train, y_train, "rbf", {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]})
    best_svc_poly, params_poly = tune_svc(X_train, y_train, "poly", {"C": [0.1, 1, 10], "degree": [2, 3]})

    print("Best params linear:", params_linear)
    print("Best params rbf:", params_rbf)
    print("Best params poly:", params_poly)

    # On repart d'un SVC "vierge" avec les meilleurs hyperparamètres trouvés,
    # pour que score_classifier() (validation croisée 5-fold) ré-entraîne
    # ces modèles depuis zéro sur ses propres folds, sans jamais réutiliser
    # les poids appris pendant le GridSearchCV ci-dessus.
    candidates = {
        # --- linéaires : attendus en tête, vu la colinéarité + séparabilité linéaire déjà établies ---
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "LDA": LinearDiscriminantAnalysis(),
        "SVC (linear)": SVC(kernel="linear", probability=True, random_state=50, **{k: v for k, v in params_linear.items()}),
        # --- non-linéaires classiques ---
        "SVC (rbf)": SVC(kernel="rbf", probability=True, random_state=50, **{k: v for k, v in params_rbf.items()}),
        "SVC (poly)": SVC(kernel="poly", probability=True, random_state=50, **{k: v for k, v in params_poly.items()}),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=50),
        "Gradient Boosting": GradientBoostingClassifier(random_state=50),
        "Decision Tree": DecisionTreeClassifier(random_state=50),
        "KNN": KNeighborsClassifier(),
        # --- contrôles négatifs : hypothèses violées ou complexité non justifiée ---
        "GaussianNB": GaussianNB(),
        "MLPClassifier": MLPClassifier(max_iter=1000, random_state=50),
    }

    print("=" * 60)
    print("COMPARAISON DES MODÈLES (validation croisée 5-fold stratifiée)")
    print("=" * 60)

    results = {}
    for name, clf in candidates.items():
        summary = score_classifier(X, y, clf)
        results[name] = summary
        print_summary(name, summary)

    best_name = max(results, key=lambda n: results[n]["avg_precision"])
    print(f"\n>>> Modèle retenu : {best_name} (meilleur Average Precision)")

    for clf in candidates.values():
        clf.fit(X_train, y_train)

    plot_precision_recall_curves(candidates, X_test, y_test,
                                  save_path=os.path.join(output_dir, "precision_recall_curves.png"))
    plot_roc_curves(candidates, X_test, y_test,
                     save_path=os.path.join(output_dir, "roc_curves.png"))
    plot_threshold_tradeoff(candidates[best_name], X_test, y_test,
                             save_path=os.path.join(output_dir, f"threshold_tradeoff_{best_name.replace(' ', '_')}.png"))

    print("\nGraphiques sauvegardés dans plots/")
