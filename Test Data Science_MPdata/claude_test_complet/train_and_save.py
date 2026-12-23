"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 -> Question 2 : Persistance du modèle de production
=============================================================================

Ce script est le seul endroit où le modèle est RÉELLEMENT entraîné et
sauvegardé sur disque. Le webservice Flask de la Question 2 ne fera plus
jamais tourner ce code : il se contentera de charger les artefacts produits
ici via `joblib.load`. C'est la séparation standard entre un pipeline
d'entraînement (offline, lancé une fois ou périodiquement) et un service
d'inférence (online, doit répondre en millisecondes).

Artefacts produits dans artifacts/ :
  - model.joblib          : LogisticRegression entraînée sur 100% des données
  - scaler.joblib         : StandardScaler fitté (même transformation
                             qu'à l'entraînement, appliquée aux nouvelles
                             requêtes)
  - background_X.joblib   : données standardisées, nécessaires comme
                             référence pour shap.LinearExplainer au moment
                             de l'inférence
  - metadata.json         : noms des features (ordre exact attendu par le
                             modèle), seuil de décision retenu, hypothèses
                             de coût/gain, date d'entraînement, métriques
                             de validation
"""

import os
import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              precision_score, recall_score)

from test_clement1 import load_data
from interpretabilite_1 import train_final_model
from business_threshold import (
    optimal_threshold_theoretical,
    optimal_threshold_empirical,
    out_of_fold_probabilities,
)

ARTIFACTS_DIR = "artifacts"

# ASSUMPTIONS METIER - a remplacer par les vrais chiffres de l'investisseur
GAIN_TP = 1.0
COST_FP = 2.0


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # --- 1. Entraînement du modèle de production (100% des données) ---
    ctx = train_final_model("nba_logreg.csv")
    model, scaler, X, y = ctx["model"], ctx["scaler"], ctx["X"], ctx["y"]
    feature_names = list(ctx["feature_names"])

    # --- 2. Validation hors-échantillon (pour reporter des métriques
    #        honnêtes dans metadata.json, PAS calculées sur le modèle
    #        de production qui, lui, a vu 100% des données) ---
    cv_model = LogisticRegression(max_iter=1000, random_state=50)
    y_score_oof = out_of_fold_probabilities(cv_model, X, y)

    # --- 3. Seuil de décision orienté métier ---
    t_theo = optimal_threshold_theoretical(GAIN_TP, COST_FP)
    t_emp, ev_emp, _, _ = optimal_threshold_empirical(y, y_score_oof, GAIN_TP, COST_FP)
    # on retient le seuil EMPIRIQUE (validé sur données hors-échantillon,
    # tient compte d'une éventuelle mauvaise calibration)
    decision_threshold = float(t_emp)

    y_pred_oof = (y_score_oof >= decision_threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y, y_score_oof)),
        "average_precision": float(average_precision_score(y, y_score_oof)),
        "precision_at_threshold": float(precision_score(y, y_pred_oof)),
        "recall_at_threshold": float(recall_score(y, y_pred_oof)),
    }

    # --- 4. Persistance des artefacts ---
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "model.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.joblib"))
    joblib.dump(X, os.path.join(ARTIFACTS_DIR, "background_X.joblib"))

    metadata = {
        "model_class": model.__class__.__name__,
        "feature_names": feature_names,   # ORDRE EXACT attendu par le modèle
        "decision_threshold": decision_threshold,
        "decision_threshold_theoretical": float(t_theo),
        "cost_assumptions": {"gain_tp": GAIN_TP, "cost_fp": COST_FP},
        "validation_metrics_out_of_fold": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_training_samples": int(X.shape[0]),
    }
    with open(os.path.join(ARTIFACTS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Artefacts sauvegardés dans", ARTIFACTS_DIR)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
