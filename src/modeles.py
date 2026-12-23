"""Modèles comparés. Tous prédisent le logarithme de la mortalité, puis reviennent à l'échelle d'origine."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

CIBLE = "mortalite_moins_5_ans"
EN_LOG = ["revenu_par_personne", "depenses_sante_publiques"]
EN_CLAIR = ["annees_ecole_femmes", "acces_eau_pct", "acces_assainissement_pct", "population_urbaine_pct"]
VARIABLES = EN_LOG + EN_CLAIR
LIBELLES = {
    "revenu_par_personne": "Revenu par personne",
    "depenses_sante_publiques": "Dépenses publiques de santé",
    "annees_ecole_femmes": "Années d'école des femmes",
    "acces_eau_pct": "Accès à l'eau",
    "acces_assainissement_pct": "Accès à l'assainissement",
    "population_urbaine_pct": "Population urbaine",
}


def _log(regresseur):
    return TransformedTargetRegressor(regresseur, func=np.log, inverse_func=np.exp)


def _lineaire(en_log, en_clair):
    prep = ColumnTransformer([
        ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), en_log),
        ("clair", StandardScaler(), en_clair)])
    return _log(make_pipeline(prep, RidgeCV(np.logspace(-3, 3, 13))))


def construire():
    return {
        "Référence : revenu seul": _lineaire(["revenu_par_personne"], []),
        "Régression linéaire (Ridge)": _lineaire(EN_LOG, EN_CLAIR),
        "Forêt aléatoire": _log(RandomForestRegressor(400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)),
        "Gradient boosting": _log(HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, random_state=42)),
    }
