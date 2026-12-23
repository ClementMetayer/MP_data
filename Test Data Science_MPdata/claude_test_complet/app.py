"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 2 : Intégration en webservice (API REST)
=============================================================================

Choix de librairie : Flask, pour sa simplicité pour un service à un seul
endpoint métier — pas besoin de l'ORM/admin/auth de Django ici.

ENDPOINTS
---------
GET  /health           -> vérifie que le service tourne et que le modèle
                           est chargé (utile pour un load balancer / des
                           tests d'intégration)
GET  /model-info        -> métadonnées du modèle déployé (features
                           attendues, seuil de décision, métriques de
                           validation) : sert de documentation vivante
                           pour le consommateur de l'API
POST /predict            -> requête unitaire sur UN joueur

CONTRAT DE L'ENDPOINT POST /predict
--------------------------------------
Requête :
    Content-Type: application/json
    {
      "GP": 45, "MIN": 22.3, "PTS": 8.1, "FGM": 3.2, "FGA": 7.4,
      "FG%": 43.2, "3P Made": 0.3, "3PA": 1.1, "3P%": 27.3,
      "FTM": 1.8, "FTA": 2.4, "FT%": 75.0, "OREB": 1.1, "DREB": 2.4,
      "REB": 3.5, "AST": 2.0, "STL": 0.8, "BLK": 0.3, "TOV": 1.2
    }
    (19 champs numériques, voir GET /model-info pour la liste exacte)

Réponse 200 :
    {
      "probability_5yrs": 0.42,
      "recommend_investment": false,
      "decision_threshold_used": 0.685,
      "top_contributions": [...],
      "model_version": {...}
    }

Réponse 400 (champ manquant, inconnu, ou mal typé) :
    {"error": "Champs manquants : ['GP']"}
"""

from flask import Flask, request, jsonify

from inference import predict_player, load_artifacts, InvalidPlayerInput

app = Flask(__name__)

# Charger les artefacts au DEMARRAGE du serveur, pas à chaque requête
# (load_artifacts() est mis en cache après le premier appel, mais on
# l'appelle ici explicitement pour échouer vite si les artefacts sont
# absents, plutôt qu'à la première requête d'un utilisateur).
load_artifacts()


@app.get("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.get("/model-info")
def model_info():
    metadata = load_artifacts()["metadata"]
    return jsonify(metadata), 200


@app.post("/predict")
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type doit être application/json"}), 400

    raw_features = request.get_json(silent=True)
    if raw_features is None or not isinstance(raw_features, dict):
        return jsonify({"error": "Corps de requête JSON invalide, un objet est attendu"}), 400

    try:
        result = predict_player(raw_features)
    except InvalidPlayerInput as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        # tout autre échec inattendu (bug, artefact corrompu, ...) :
        # ne jamais faire fuiter la stack trace au client
        app.logger.exception("Erreur inattendue lors de la prédiction")
        return jsonify({"error": "Erreur interne du serveur"}), 500

    return jsonify(result), 200


if __name__ == "__main__":
    # debug=True uniquement en développement local (auto-reload, stack
    # traces détaillées) — à retirer avant un déploiement en production,
    # où on utiliserait plutôt un serveur WSGI comme gunicorn.
    app.run(debug=True, port=5000)
