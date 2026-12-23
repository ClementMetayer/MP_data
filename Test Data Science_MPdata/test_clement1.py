"""

MP DATA - Test technique Data Scientist Junior
Clement METAYER - aout 2026
clement.metayer1@grenoble-inp.org // metayerclement1@gmail.com

Question 1 : Choix du classifieur

On veut prédire si un joueur NBA débutant va durer >= 5 ans en NBA (TARGET_5Yrs = 1) à partir de ses statistiques de rookie, pour conseiller
des investisseurs qui veulent investirent sur un futur talent.

En analysant les consignes, je constate que la métrique fournie dans le template (recall) n'est pas la plus pertinente pour ce
cas d'usage : elle ne pénalise pas les faux positifs (les athlètes qui ne valent rien), alors que c'est une perte importante pour l'investisseur. 
On complète donc avec d'autres métriques pertinentes pour notre cas : AP (Average Precision), F1-score, F-beta avec beta=0.5 (pondère davantage la precision que le recall), ROC-AUC.
"""

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.metrics import (confusion_matrix, recall_score, precision_score, f1_score, fbeta_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis



def tune_svc(X, y, kernel, param_grid, cv=5):
    """
    Sélection des paramètres du SVC via validation croisée stratifiée (GridSearchCV)
    Retourne le meilleur classifieur entraîné et les meilleurs paramètres.
    """
    grid = GridSearchCV(
        SVC(kernel=kernel, probability=True, random_state=50),
        param_grid, scoring="average_precision", cv=cv,)
    grid.fit(X, y)
    return grid.best_estimator_, grid.best_params_



# 1. Chargement et nettoyage des données.

def load_data(path="nba_logreg.csv"):
    """
    Charge les données depuis un fichier CSV et effectue le nettoyage initial donné dans l'énoncé (remplacement des NaN par 0 pour 3P%).
    Retourne X_raw (features), labels (TARGET_5Yrs), feature_names, et names (noms des joueurs).
    """
    df = pd.read_csv(path)

    names = df["Name"].values.tolist()
    labels = df["TARGET_5Yrs"].values.astype(int)
    feature_names = df.drop(["TARGET_5Yrs", "Name"], axis=1).columns.values
    X_raw = df.drop(["TARGET_5Yrs", "Name"], axis=1).values.astype(float)
    X_raw[np.isnan(X_raw)] = 0.0
    return X_raw, labels, feature_names, names


# =============================================================================
# 2. EXPLICATIONS MATHÉMATIQUES : PRECISION, RECALL, ET LES COURBES
# =============================================================================
"""
Un classifieur binaire (Logistic Regression, Random Forest, ...) ne produit
pas directement une classe 0/1 : il produit un score / une probabilité
    p(x) = P(y = 1 | x)  in [0, 1]
et on décide la classe finale via un SEUIL t :
    ŷ(x) = 1  si p(x) >= t
    ŷ(x) = 0  sinon
Par défaut t = 0.5, mais RIEN n'impose ce choix : c'est un paramètre de
décision métier.

À partir de la matrice de confusion (TP, FP, TN, FN) obtenue pour un seuil
t donné, on définit :

    Precision(t) = TP / (TP + FP)   -> "Parmi les joueurs qu'on recommande
                                         d'investir, quelle proportion dure
                                         réellement 5 ans ?"
    Recall(t)    = TP / (TP + FN)   -> "Parmi les joueurs qui durent
                                         réellement 5 ans, quelle proportion
                                         a-t-on su repérer ?"

Quand t augmente (on devient plus exigeant pour dire "1") :
    - Recall diminue ou reste stable (on rate plus de vrais positifs)
    - Precision augmente ou reste stable (les positifs restants sont plus
      "sûrs")
=> Precision et Recall évoluent en sens quasi opposé : c'est un ARBITRAGE,
   pas un problème à résoudre indépendamment.

LA COURBE PRECISION-RECALL (PR curve)
--------------------------------------
On fait varier t de 1 à 0 et on trace, pour chaque valeur, le point
(Recall(t), Precision(t)). La courbe résume TOUS les compromis possibles
sans fixer t à l'avance. L'aire sous la courbe (Average Precision, AP)
est une métrique unique, indépendante du seuil, qui résume la qualité
du classifieur : plus elle est proche de 1, meilleur le modèle.

LA COURBE ROC
-------------
Même logique mais on trace (FPR(t), TPR(t)) avec :
    TPR(t) = Recall(t) = TP / (TP + FN)
    FPR(t) = FP / (FP + TN)   ("taux de fausses alertes")
L'AUC-ROC mesure P(score(positif) > score(négatif)) pour une paire
tirée au hasard : la probabilité que le modèle classe correctement un
positif au-dessus d'un négatif.

ROC vs PR ICI : nos classes sont modérément déséquilibrées (62% / 38%),
donc ROC reste informative, mais la PR curve reste préférable pour ce
problème car elle se concentre sur la classe "1" (les talents à financer),
qui est la classe d'intérêt métier direct pour l'investisseur.

CHOIX DE LA MÉTRIQUE DE DÉCISION (au lieu du recall pur du template)
---------------------------------------------------------------------
Comme les faux positifs coûtent du capital réel (voir en-tête du fichier),
optimiser uniquement le recall (comme le fait `score_classifier` fourni)
revient à maximiser la détection de talents SANS pénaliser les paris
ratés, ce qui n'est pas la priorité d'un investisseur. On propose donc de
suivre en complément :
  - le F1-score (moyenne harmonique precision/recall, équilibre neutre)
  - le F_beta-score avec beta = 0.5, qui pondère davantage la precision
    que le recall (cohérent avec le coût métier asymétrique)
  - l'Average Precision (AP), indépendante du seuil, pour comparer les
    modèles avant même de choisir un seuil de décision opérationnel.
"""


# =============================================================================
# 3. SCORING ROBUSTE (validation croisée stratifiée)
# =============================================================================

def score_classifier(X, y, classifier, n_splits=5, beta=0.5, random_state=50):
    """
    Cross-validation stratifiée (préserve le ratio 62/38 dans chaque split) pour évaluer un classifieur binaire.

    Retourne un dict de métriques moyennées sur les folds :
    confusion matrix cumulée, recall, precision, F1, F_beta, ROC-AUC, AP.
    """
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    confusion_mat = np.zeros((2, 2))
    metrics = {"recall": [], "precision": [], "f1": [], "fbeta": [],
               "roc_auc": [], "avg_precision": []}

    for train_idx, test_idx in kf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)

        # score de confiance (proba si dispo, sinon decision_function)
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
    """
    Affiche les métriques de performance d'un classifieur.
    """
    print(f"\n--- {name} ---")
    print(summary["confusion_matrix"])
    print(f"Recall        : {summary['recall']:.3f}")
    print(f"Precision     : {summary['precision']:.3f}")
    print(f"F1            : {summary['f1']:.3f}")
    print(f"F0.5 (beta=.5): {summary['fbeta']:.3f}")
    print(f"ROC-AUC       : {summary['roc_auc']:.3f}")
    print(f"Avg Precision : {summary['avg_precision']:.3f}")


# =============================================================================
# 4. FONCTIONS D'AFFICHAGE : COURBES PRECISION-RECALL ET ROC
# =============================================================================

def plot_precision_recall_curves(models, X_test, y_test, save_path=None):
    """
    models: dict {nom: classifieur déjà entraîné}
    Trace une courbe Precision-Recall par modèle sur le même graphe + la ligne de base (classifieur qui prédit toujours 1) = proportion de positifs dans y_test.
    """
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
    """
    Même principe que plot_precision_recall_curves mais pour la courbe ROC.
    """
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
    """
    Trace precision ET recall en fonction du seuil t explicitement, pour choisir un seuil opérationnel (utile pour la Question 2 : quel
    seuil utiliser dans le webservice ?).
    """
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

def summary_to_row(name, summary):
    """
    Transforme le dict de métriques d'un classifieur en une ligne de tableau pour l'affichage comparatif.
    """
    return {
        "Modèle": name,
        "Recall": summary["recall"],
        "Precision": summary["precision"],
        "F1": summary["f1"],
        "F0.5": summary["fbeta"],
        "ROC-AUC": summary["roc_auc"],
        "Avg Precision": summary["avg_precision"],
        "TP": summary["confusion_matrix"][1, 1],
        "FP": summary["confusion_matrix"][0, 1],
        "FN": summary["confusion_matrix"][1, 0],
        "TN": summary["confusion_matrix"][0, 0],
    }


def plot_table_auto(df, save_path=None, font_size=9):
    """
    Affiche un tableau pandas dans une figure matplotlib avec largeur de colonnes auto-ajustée.
    """
    import matplotlib.pyplot as plt

    # --- 1) Calcul de la largeur optimale des colonnes ---
    col_widths = []
    for col in df.columns:
        max_len = max(df[col].astype(str).map(len).max(), len(col))
        col_widths.append(max_len * 0.12)  # facteur empirique

    total_width = sum(col_widths)
    fig_height = 0.6 + 0.4 * len(df)

    fig, ax = plt.subplots(figsize=(total_width, fig_height))
    ax.axis("off")

    # --- 2) Création du tableau ---
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)

    # --- 3) Ajustement des largeurs de colonnes ---
    for i, width in enumerate(col_widths):
        table.auto_set_column_width(i)
        for key, cell in table.get_celld().items():
            if key[1] == i:  # colonne i
                cell.set_width(width)

    # --- 4) Sauvegarde ---
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()




# =============================================================================
# 5. PIPELINE PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    """
    Pipeline principal : charge les données, entraîne plusieurs modèles, résume les performances, trace les courbes PR et ROC, et sauvegarde les figures."""

    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    X_raw, y, feature_names, names = load_data("nba_logreg.csv")

    # StandardScaler plutôt que MinMaxScaler : plus robuste aux outliers  et attendu par LogisticRegression (features à moyenne 0 / variance 1 pour une
    # convergence stable du solveur).
    X = StandardScaler().fit_transform(X_raw)

    # Split train/test unique, stratifié pour tracer les courbes.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=50)

    best_svc_linear, params_linear = tune_svc(X, y, "linear", {"C": [0.01, 0.1, 1, 10]})
    best_svc_rbf, params_rbf = tune_svc(X, y, "rbf", {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]})
    best_svc_poly, params_poly = tune_svc(X, y, "poly", {"C": [0.1, 1, 10], "degree": [2, 3]})

    candidates = {
        best_svc_linear.__class__.__name__ + " (linear)": best_svc_linear,
        best_svc_rbf.__class__.__name__ + " (rbf)": best_svc_rbf,
        best_svc_poly.__class__.__name__ + " (poly)": best_svc_poly,
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=50),
        "Gradient Boosting": GradientBoostingClassifier(random_state=50),
        "KNN": KNeighborsClassifier(),
        "GaussianNB": GaussianNB(),
        "MLPClassifier": MLPClassifier(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "LDA": LinearDiscriminantAnalysis(),
    }

    print("=" * 60)
    print("COMPARAISON DES MODÈLES (validation croisée 5-fold stratifiée)")
    print("=" * 60)

    rows = []
    results = {}

    for name, clf in candidates.items():
        summary = score_classifier(X, y, clf)
        results[name] = summary
        rows.append(summary_to_row(name, summary))

    df_results = pd.DataFrame(rows)
    print(df_results)

    df_results = df_results.round(3).sort_values(by="Avg Precision", ascending=False).reset_index(drop=True)

    df_cm = pd.DataFrame([
        [name,
        summary["confusion_matrix"][1,1],
        summary["confusion_matrix"][0,1],
        summary["confusion_matrix"][1,0],
        summary["confusion_matrix"][0,0]]
        for name, summary in results.items()
    ], columns=["Modèle", "TP", "FP", "FN", "TN"]).round(3)

    plot_table_auto(df_cm, save_path=os.path.join(output_dir, "table_confusion.png"))

    def fmt_params(d):
        return {k: round(v, 2) if isinstance(v, (int, float)) else v for k, v in d.items()}

    df_params = pd.DataFrame([
        ["SVC linear", fmt_params(params_linear)],
        ["SVC rbf", fmt_params(params_rbf)],
        ["SVC poly", fmt_params(params_poly)],
        ], columns=["Modèle", "Meilleurs paramètres"])

    plot_table_auto(df_params, save_path=os.path.join(output_dir, "table_svc_params.png"))
    plot_table_auto(df_results, save_path=os.path.join(output_dir, "table_metrics.png"))
    # Sélection du meilleur modèle sur l'Average Precision (métrique
    # indépendante du seuil, la plus pertinente pour ce use-case)
    best_name = max(results, key=lambda n: results[n]["avg_precision"])
    print(f"\n>>> Modèle retenu : {best_name} (meilleur Average Precision)")

    # Ré-entraînement de tous les modèles sur le split train/test pour tracer les courbes comparatives
    for clf in candidates.values():
        clf.fit(X_train, y_train)

    plot_precision_recall_curves(candidates, X_test, y_test,
                                  save_path=os.path.join(output_dir, "precision_recall_curves.png"))
    plot_roc_curves(candidates, X_test, y_test,
                     save_path=os.path.join(output_dir, "roc_curves.png"))
    plot_threshold_tradeoff(candidates[best_name], X_test, y_test,
                             save_path=os.path.join(output_dir, f"threshold_tradeoff_{best_name.replace(' ', '_')}.png"))

    print("\nGraphiques sauvegardés : precision_recall_curves.png, "
          "roc_curves.png, threshold_tradeoff_*.png")