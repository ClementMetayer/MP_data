"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 (complément) : Interprétabilité
=============================================================================

OBJECTIF
--------
Le use-case est un OUTIL D'AIDE A LA DECISION pour un investisseur : il ne
suffit pas de sortir un score, il faut pouvoir justifier CE SCORE joueur
par joueur. On propose deux niveaux de lecture :

1. Lecture GLOBALE : quelles stats pèsent le plus dans le modèle, et dans
   quel sens (coefficients de la régression logistique).
2. Lecture LOCALE : pour UN joueur donné, quelle est la contribution de
   chacune de ses stats à sa probabilité prédite (valeurs de Shapley /
   SHAP). C'est ce niveau qui est directement réutilisable dans l'API de
   la Question 2 (champ "explanation" de la réponse JSON).

RAPPEL MATHEMATIQUE : COEFFICIENTS D'UNE REGRESSION LOGISTIQUE
-----------------------------------------------------------------
Le modèle calcule un score linéaire puis l'écrase par une sigmoïde :
    z(x) = b0 + sum_i (w_i * x_i)
    p(x) = 1 / (1 + exp(-z(x)))
Comme les features x_i sont STANDARDISÉES (moyenne 0, écart-type 1) avant
l'entraînement, les poids w_i sont directement COMPARABLES entre eux :
w_i représente l'effet sur le score z d'une variation d'un écart-type de
la feature i, toutes les autres étant fixées. Sans standardisation, un
FGA (qui varie sur ~0-15) et un FT% (qui varie sur 0-1) auraient des
coefficients non comparables même si leur pouvoir prédictif était
identique.
    w_i > 0  -> la feature pousse la prédiction vers "dure >= 5 ans"
    w_i < 0  -> la feature pousse la prédiction vers "dure < 5 ans"

RAPPEL MATHEMATIQUE : VALEURS DE SHAPLEY (SHAP)
-----------------------------------------------
Pour une prédiction individuelle p(x), on veut répartir l'écart entre
cette prédiction et la prédiction moyenne E[p(x)] entre les features.
La valeur de Shapley de la feature i est la moyenne, sur TOUS les
sous-ensembles S de features ne contenant pas i, de la contribution
marginale d'ajouter i à S :
    phi_i = sum_{S} [ |S|!(n-|S|-1)! / n! ] * ( v(S U {i}) - v(S) )
où v(S) est la prédiction du modèle en ne "connaissant" que les features
de S (les autres étant marginalisées). C'est la seule façon de répartir
la prédiction entre features qui respecte à la fois l'additivité
(sum_i phi_i = p(x) - E[p(x)]) et la symétrie (deux features avec
contribution identique reçoivent le même score). Pour un modèle LINEAIRE
comme la régression logistique, cela se simplifie exactement en :
    phi_i = w_i * (x_i - E[x_i])
ce qui est calculé de façon exacte (pas approximée) par shap.LinearExplainer.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import shap

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from test_clement1 import load_data


# =============================================================================
# 1. ENTRAINEMENT DU MODELE FINAL (Logistic Regression, retenu en Q1)
# =============================================================================

X_raw, y, feature_names, names = load_data("nba_logreg.csv")

scaler = StandardScaler().fit(X_raw)
X = scaler.transform(X_raw)

model = LogisticRegression(max_iter=1000, random_state=50)
model.fit(X, y)


# =============================================================================
# 2. LECTURE GLOBALE : COEFFICIENTS DE LA REGRESSION LOGISTIQUE
# =============================================================================

def plot_coefficients(model, feature_names, save_path=None):
    coefs = model.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1]

    plt.figure(figsize=(8, 6))
    colors = ["#2ca02c" if c > 0 else "#d62728" for c in coefs[order]]
    plt.barh(range(len(order)), coefs[order], color=colors)
    plt.yticks(range(len(order)), feature_names[order])
    plt.gca().invert_yaxis()
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Coefficient (feature standardisée)")
    plt.title("Poids de chaque stat dans le score du modèle\n"
              "(vert = pousse vers 'carrière >= 5 ans', rouge = vers '< 5 ans')")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()

    df_coefs = pd.DataFrame({"feature": feature_names[order],
                              "coefficient": coefs[order]})
    return df_coefs


# =============================================================================
# 3. LECTURE GLOBALE : IMPORTANCE SHAP MOYENNE
# =============================================================================

def compute_shap_values(model, X, background=None):
    """
    LinearExplainer : calcul EXACT (pas approximé) des valeurs de Shapley
    pour un modèle linéaire, avec X comme distribution de référence pour
    E[x_i].
    """
    if background is None:
        background = X
    explainer = shap.LinearExplainer(model, background)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values


def plot_shap_summary(shap_values, X, feature_names, save_path=None):
    plt.figure()
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# =============================================================================
# 4. LECTURE LOCALE : EXPLICATION PAR JOUEUR (réutilisable en Q2)
# =============================================================================

def explain_player(model, scaler, feature_names, raw_features, background_X, top_k=5):
    """
    Explique la prédiction pour UN joueur à partir de ses stats brutes
    (non standardisées) -> c'est exactement le format que recevra
    l'endpoint /predict de la Q2.

    :param raw_features: array-like de shape (n_features,) dans le même
        ordre que feature_names, valeurs BRUTES (avant scaling)
    :param background_X: dataset standardisé servant de référence pour
        E[x_i] (typiquement l'ensemble d'entraînement)
    :return: dict prêt à être sérialisé en JSON
    """
    x_scaled = scaler.transform(np.asarray(raw_features).reshape(1, -1))
    proba = model.predict_proba(x_scaled)[0, 1]

    explainer = shap.LinearExplainer(model, background_X)
    shap_vals = explainer.shap_values(x_scaled)[0]

    contributions = sorted(
        zip(feature_names, raw_features, shap_vals),
        key=lambda t: abs(t[2]), reverse=True
    )

    return {
        "probability_5yrs": float(proba),
        "prediction": int(proba >= 0.5),
        "base_probability": float(1 / (1 + np.exp(-explainer.expected_value))),
        "top_contributions": [
            {
                "feature": feat,
                "value": float(val),
                "impact": float(contrib),  # >0 pousse vers 1, <0 vers 0
                "direction": "positif" if contrib > 0 else "négatif",
            }
            for feat, val, contrib in contributions[:top_k]
        ],
    }


def plot_player_waterfall(model, scaler, feature_names, raw_features,
                           background_X, player_name="Joueur", save_path=None):
    x_scaled = scaler.transform(np.asarray(raw_features).reshape(1, -1))
    explainer = shap.LinearExplainer(model, background_X)
    shap_vals = explainer.shap_values(x_scaled)[0]

    explanation = shap.Explanation(
        values=shap_vals,
        base_values=explainer.expected_value,
        data=x_scaled[0],
        feature_names=list(feature_names),
    )
    plt.figure()
    shap.plots.waterfall(explanation, show=False)
    plt.title(f"Contribution de chaque stat à la prédiction — {player_name}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# =============================================================================
# 5. DEMO
# =============================================================================

if __name__ == "__main__":

    output_dir = "plots_interpretability"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("LECTURE GLOBALE : coefficients de la régression logistique")
    print("=" * 60)
    df_coefs = plot_coefficients(model, feature_names, save_path=os.path.join(output_dir, "coefficients.png"))
    print(df_coefs.to_string(index=False))

    print("\n" + "=" * 60)
    print("LECTURE GLOBALE : importance SHAP moyenne")
    print("=" * 60)
    explainer, shap_values = compute_shap_values(model, X)
    plot_shap_summary(shap_values, X, feature_names, save_path=os.path.join(output_dir, "shap_summary.png"))
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    df_shap = pd.DataFrame({"feature": feature_names, "mean_|shap|": mean_abs_shap})
    df_shap = df_shap.sort_values("mean_|shap|", ascending=False)
    print(df_shap.to_string(index=False))

    print("\n" + "=" * 60)
    print("LECTURE LOCALE : explication pour un joueur exemple")
    print("=" * 60)
    example_idx = 0
    example_name = names[example_idx]
    example_raw = X_raw[example_idx]
    result = explain_player(model, scaler, feature_names, example_raw, X, top_k=5)
    print(f"Joueur : {example_name}")

    import json
    print(json.dumps(result, indent=2, ensure_ascii=False))

    plot_player_waterfall(model, scaler, feature_names, example_raw, X, player_name=example_name, save_path=os.path.join(output_dir, "waterfall_example_player.png"))

    print("\nGraphiques sauvegardés : coefficients.png, shap_summary.png, "
          "waterfall_example_player.png")