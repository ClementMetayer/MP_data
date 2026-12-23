"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 -> Question 2 : Module d'inférence
=============================================================================

Ce module ne fait JAMAIS d'entraînement : il charge les artefacts produits
par `train_and_save.py` et expose une seule fonction, `predict_player()`,
qui prend les stats brutes d'UN joueur et retourne une décision + une
explication. C'est directement le corps attendu par l'endpoint POST
/predict de la Question 2 (Flask n'aura qu'à parser le JSON entrant et
appeler cette fonction).
"""

import os
import json

import numpy as np
import joblib
import shap

ARTIFACTS_DIR = "artifacts"

_CACHE = {}  # évite de recharger les artefacts à chaque requête


class InvalidPlayerInput(ValueError):
    """Levée quand les features reçues ne correspondent pas au contrat de l'API."""
    pass


def load_artifacts(artifacts_dir=ARTIFACTS_DIR):
    """
    Charge (une seule fois, via cache module-level) le modèle, le scaler,
    les données de fond SHAP et les métadonnées. C'est cet appel qu'un
    serveur Flask fera au démarrage (pas à chaque requête).
    """
    if _CACHE:
        return _CACHE

    model = joblib.load(os.path.join(artifacts_dir, "model.joblib"))
    scaler = joblib.load(os.path.join(artifacts_dir, "scaler.joblib"))
    background_X = joblib.load(os.path.join(artifacts_dir, "background_X.joblib"))
    with open(os.path.join(artifacts_dir, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)

    # Le masker par défaut sous-échantillonne le fond à 100 lignes pour la
    # performance. On construit un masker explicite gardant les 1340 lignes
    # (ça reste rapide) pour un calcul EXACT de E[x_i], cohérent avec ce qui
    # a été démontré dans interpretabilite_1.py.
    masker = shap.maskers.Independent(background_X, max_samples=background_X.shape[0])
    explainer = shap.LinearExplainer(model, masker)

    _CACHE.update({
        "model": model,
        "scaler": scaler,
        "background_X": background_X,
        "metadata": metadata,
        "explainer": explainer,
    })
    return _CACHE


def validate_and_order_features(raw_features: dict, feature_names: list) -> np.ndarray:
    """
    Vérifie que raw_features contient EXACTEMENT les champs attendus par
    le modèle (ni manquants, ni superflus, ni mal typés), et les remet
    dans l'ordre exact utilisé à l'entraînement (feature_names) — un
    dict Python n'a pas d'ordre garanti côté appelant, donc on ne peut
    jamais supposer que le JSON reçu respecte l'ordre du modèle.
    """
    missing = [f for f in feature_names if f not in raw_features]
    if missing:
        raise InvalidPlayerInput(f"Champs manquants : {missing}")

    extra = [f for f in raw_features if f not in feature_names]
    if extra:
        raise InvalidPlayerInput(f"Champs inconnus (non utilisés par le modèle) : {extra}")

    values = []
    for f in feature_names:
        v = raw_features[f]
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise InvalidPlayerInput(f"Le champ '{f}' doit être numérique, reçu : {v!r}")
        values.append(float(v))

    return np.array(values)


def predict_player(raw_features: dict, top_k: int = 5) -> dict:
    """
    Point d'entrée unique pour la Q2.

    :param raw_features: dict {nom_feature: valeur_brute}, ex.
        {"GP": 45, "MIN": 22.3, "PTS": 8.1, ...} (19 champs, voir
        metadata["feature_names"] pour la liste et l'ordre canoniques)
    :return: dict JSON-serialisable avec la décision et son explication
    """
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    explainer = artifacts["explainer"]
    metadata = artifacts["metadata"]
    feature_names = metadata["feature_names"]
    threshold = metadata["decision_threshold"]

    x_raw = validate_and_order_features(raw_features, feature_names)
    x_scaled = scaler.transform(x_raw.reshape(1, -1))

    proba = float(model.predict_proba(x_scaled)[0, 1])
    shap_vals = explainer.shap_values(x_scaled)[0]

    contributions = sorted(
        zip(feature_names, x_raw, shap_vals),
        key=lambda t: abs(t[2]), reverse=True
    )

    return {
        "probability_5yrs": round(proba, 4),
        "recommend_investment": bool(proba >= threshold),
        "decision_threshold_used": threshold,
        "top_contributions": [
            {
                "feature": feat,
                "value": float(val),
                "impact": round(float(contrib), 4),
                "direction": "positif" if contrib > 0 else "négatif",
            }
            for feat, val, contrib in contributions[:top_k]
        ],
        "model_version": {
            "model_class": metadata["model_class"],
            "trained_at": metadata["trained_at"],
        },
    }


if __name__ == "__main__":
    # Petite démo : on reprend un joueur réel du dataset pour vérifier
    # que le pipeline complet (artefacts -> prédiction -> explication)
    # fonctionne de bout en bout, exactement comme le fera l'API.
    import pandas as pd

    df = pd.read_csv("nba_logreg.csv")
    example = df.iloc[0]
    feature_names = load_artifacts()["metadata"]["feature_names"]
    raw_features = {f: (0.0 if pd.isna(example[f]) else float(example[f]))
                    for f in feature_names}

    print(f"Joueur test : {example['Name']}")
    result = predict_player(raw_features)
    print(json.dumps(result, indent=2, ensure_ascii=False))
