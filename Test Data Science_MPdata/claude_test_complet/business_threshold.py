"""
=============================================================================
MP DATA - Test technique Data Scientist Junior/Confirmé
Question 1 (complément) : Seuil de décision orienté métier
=============================================================================

PROBLEME AVEC LE SEUIL PAR DEFAUT (t = 0.5)
---------------------------------------------
`predict()` utilise implicitement t=0.5 : investir si P(5 ans) > 50%. Ce
seuil n'a AUCUNE justification métier, seulement mathématique (c'est le
point où les deux classes sont a priori équiprobables). Or comme établi
dès le départ de ce projet : les coûts des deux erreurs ne sont PAS
symétriques pour un investisseur :
  - Investir sur un joueur qui ne dure pas 5 ans (Faux Positif) -> perte
    de capital réelle, notée C (Cost).
  - Ne pas investir sur un joueur qui aurait duré 5 ans (Faux Négatif)
    -> opportunité manquée, coût nul en cash (on ne perd pas d'argent,
    on n'en gagne juste pas).
  - Investir sur un joueur qui dure 5 ans (Vrai Positif) -> gain G (Gain).
  - Ne pas investir sur un joueur qui ne dure pas 5 ans (Vrai Négatif)
    -> statu quo, gain nul.

DERIVATION DU SEUIL OPTIMAL (théorie de la décision bayésienne)
------------------------------------------------------------------
Pour un joueur x de probabilité prédite p = P(y=1 | x), la valeur
espérée de la décision "investir" est :
    EV(investir | x) = p * G - (1 - p) * C
La valeur espérée de "ne pas investir" est :
    EV(ne pas investir | x) = 0
La décision optimale est d'investir si EV(investir) > EV(ne pas investir) :
    p * G - (1 - p) * C > 0
    p * G > C - p * C
    p * (G + C) > C
    p > C / (G + C)

=> Le seuil optimal n'est PAS 0.5, c'est :
    t* = C / (G + C)

Interprétation :
  - Si C = G (pertes et gains symétriques) -> t* = 0.5 (seuil par défaut,
    cas particulier).
  - Si C > G (perdre fait plus mal que ce que rapporte un gain, profil
    d'investisseur PRUDENT) -> t* > 0.5 : on exige une probabilité plus
    élevée avant de recommander un investissement.
  - Si C < G (le gain potentiel dépasse largement la perte, profil
    VENTURE / recherche de pépites) -> t* < 0.5 : on peut recommander
    un joueur même si les chances sont un peu inférieures à 50/50, car le
    gain espéré compense le risque (logique proche du capital-risque).

Ce résultat ne dépend QUE du ratio C/G, pas de leurs valeurs absolues :
doubler C et G en même temps ne change rien à t*.

LIMITE IMPORTANTE
------------------
Cette formule suppose les probabilités p(x) BIEN CALIBREES (p=0.7 doit
vouloir dire que 70% des joueurs à ce score durent effectivement 5 ans).
On valide donc ce seuil théorique par une recherche EMPIRIQUE du seuil
qui maximise la valeur espérée sur des probabilités hors-échantillon
(cross-validation), pour détecter un éventuel écart dû à une mauvaise
calibration.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict


# =============================================================================
# 1. SEUIL THEORIQUE (formule fermée)
# =============================================================================

def optimal_threshold_theoretical(gain_tp, cost_fp):
    """t* = C / (G + C)"""
    return cost_fp / (gain_tp + cost_fp)


# =============================================================================
# 2. SEUIL EMPIRIQUE (recherche sur probabilités hors-échantillon)
# =============================================================================

def out_of_fold_probabilities(model, X, y, n_splits=5, random_state=50):
    """
    Probabilités prédites en cross-validation : chaque joueur est prédit
    par un modèle qui ne l'a PAS vu à l'entraînement. Nécessaire pour ne
    pas biaiser le choix du seuil avec des probabilités sur-optimistes
    (le modèle final, lui, est réentraîné sur 100% des données une fois
    le seuil validé).
    """
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_score = cross_val_predict(model, X, y, cv=kf, method="predict_proba")[:, 1]
    return y_score


def expected_value_curve(y_true, y_score, gain_tp, cost_fp,
                          cost_fn=0.0, benefit_tn=0.0, n_thresholds=199):
    """
    Calcule la valeur espérée totale pour chaque seuil t in (0,1), à
    partir de la matrice de confusion réelle obtenue à ce seuil.
    """
    thresholds = np.linspace(0.005, 0.995, n_thresholds)
    evs = np.zeros_like(thresholds)

    for i, t in enumerate(thresholds):
        y_pred = (y_score >= t).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        evs[i] = tp * gain_tp - fp * cost_fp - fn * cost_fn + tn * benefit_tn

    return thresholds, evs


def optimal_threshold_empirical(y_true, y_score, gain_tp, cost_fp, **kwargs):
    thresholds, evs = expected_value_curve(y_true, y_score, gain_tp, cost_fp, **kwargs)
    best_idx = np.argmax(evs)
    return thresholds[best_idx], evs[best_idx], thresholds, evs


# =============================================================================
# 3. VISUALISATION
# =============================================================================

def plot_expected_value_curve(thresholds, evs, t_theoretical, t_empirical,
                               gain_tp, cost_fp, save_path=None):
    plt.figure(figsize=(8, 5.5))
    plt.plot(thresholds, evs, label="Valeur espérée totale (hors-échantillon)")
    plt.axvline(t_theoretical, color="green", linestyle="--",
                label=f"t* théorique = {t_theoretical:.3f}")
    plt.axvline(t_empirical, color="red", linestyle=":",
                label=f"t* empirique = {t_empirical:.3f}")
    plt.axvline(0.5, color="gray", linestyle="-", alpha=0.4,
                label="t = 0.5 (défaut, non justifié)")
    plt.xlabel("Seuil de décision t")
    plt.ylabel(f"Valeur espérée (unités : G={gain_tp}, C={cost_fp})")
    plt.title("Valeur espérée en fonction du seuil de décision")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# =============================================================================
# 4. DEMO
# =============================================================================

if __name__ == "__main__":
    import os
    from sklearn.linear_model import LogisticRegression
    from interpretabilite_1 import train_final_model

    output_dir = "plots_threshold"
    os.makedirs(output_dir, exist_ok=True)

    ctx = train_final_model("nba_logreg.csv")
    X, y = ctx["X"], ctx["y"]

    # ASSUMPTION A REMPLACER PAR LES VRAIS CHIFFRES DE L'INVESTISSEUR :
    # ici, profil PRUDENT -> perdre le capital pèse 2x plus que le gain
    # potentiel d'un pari réussi (C=2, G=1, ratio est ce qui compte).
    GAIN_TP = 1.0
    COST_FP = 2.0

    t_theo = optimal_threshold_theoretical(GAIN_TP, COST_FP)
    print(f"Seuil théorique t* = C/(G+C) = {COST_FP}/({GAIN_TP}+{COST_FP}) = {t_theo:.3f}")

    model_for_cv = LogisticRegression(max_iter=1000, random_state=50)
    y_score_oof = out_of_fold_probabilities(model_for_cv, X, y)

    t_emp, ev_emp, thresholds, evs = optimal_threshold_empirical(
        y, y_score_oof, GAIN_TP, COST_FP
    )
    print(f"Seuil empirique t* (hors-échantillon) = {t_emp:.3f} "
          f"(valeur espérée = {ev_emp:.1f})")

    ev_at_05 = evs[np.argmin(np.abs(thresholds - 0.5))]
    print(f"Valeur espérée à t=0.5 (défaut) = {ev_at_05:.1f}")
    print(f"Gain de valeur espérée en utilisant t* plutôt que 0.5 : "
          f"{ev_emp - ev_at_05:+.1f} ({(ev_emp/ev_at_05 - 1)*100:+.1f}%)")

    plot_expected_value_curve(thresholds, evs, t_theo, t_emp, GAIN_TP, COST_FP,
                               save_path=os.path.join(output_dir, "expected_value_curve.png"))
    print("\nGraphique sauvegardé dans", output_dir)
