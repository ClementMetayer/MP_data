"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 (complément) : Interprétabilité
=============================================================================

CHANGEMENT PAR RAPPORT A LA VERSION PRECEDENTE
------------------------------------------------
Le chargement des données et l'entraînement du modèle ne se font plus au
niveau du module (ça re-entraînait un modèle à chaque `import`, ce qui est
incompatible avec un webservice qui importe ce module à chaque requête ou
au démarrage). Tout est maintenant encapsulé dans `train_final_model()`,
appelée explicitement par le script d'entraînement (`train_and_save.py`)
ou par le bloc `__main__` de ce fichier pour la démo.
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

def train_final_model(csv_path="nba_logreg.csv"):
    """
    Entraîne le modèle de PRODUCTION : Logistic Regression, fixée
    explicitement (pas de sélection automatique parmi plusieurs candidats
    comme dans train_classifier.py) pour garantir un modèle reproductible
    à déployer dans le webservice de la Q2.
    """
    X_raw, y, feature_names, names = load_data(csv_path)

    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    model = LogisticRegression(max_iter=1000, random_state=50)
    model.fit(X, y)

    return {
        "model": model,
        "scaler": scaler,
        "X": X,
        "X_raw": X_raw,
        "y": y,
        "feature_names": feature_names,
        "names": names,
    }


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

def explain_player(model, scaler, feature_names, raw_features, background_X,
                    threshold=0.5, top_k=5):
    """
    Explique la prédiction pour UN joueur à partir de ses stats brutes.
    `threshold` est le seuil de décision utilisé pour la recommandation
    finale (0.5 par défaut, mais voir business_threshold.py pour un choix
    orienté métier).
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
        "prediction": int(proba >= threshold),
        "decision_threshold_used": float(threshold),
        "base_probability": float(1 / (1 + np.exp(-explainer.expected_value))),
        "top_contributions": [
            {
                "feature": feat,
                "value": float(val),
                "impact": float(contrib),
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

    ctx = train_final_model("nba_logreg.csv")
    model, scaler, X, X_raw = ctx["model"], ctx["scaler"], ctx["X"], ctx["X_raw"]
    feature_names, names = ctx["feature_names"], ctx["names"]

    print("=" * 60)
    print("LECTURE GLOBALE : coefficients de la régression logistique")
    print("=" * 60)
    df_coefs = plot_coefficients(model, feature_names,
                                  save_path=os.path.join(output_dir, "coefficients.png"))
    print(df_coefs.to_string(index=False))

    print("\n" + "=" * 60)
    print("LECTURE GLOBALE : importance SHAP moyenne")
    print("=" * 60)
    explainer, shap_values = compute_shap_values(model, X)
    plot_shap_summary(shap_values, X, feature_names,
                       save_path=os.path.join(output_dir, "shap_summary.png"))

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

    plot_player_waterfall(model, scaler, feature_names, example_raw, X,
                           player_name=example_name,
                           save_path=os.path.join(output_dir, "waterfall_example_player.png"))

    print("\nGraphiques sauvegardés dans", output_dir)
