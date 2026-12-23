import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).parents[1]
sys.path.insert(0, str(RACINE / "src"))
from analyser import ecarts_par_pays, intervalle_mae, plis, predire_hors_pays  # noqa: E402
from modeles import CIBLE, VARIABLES, construire  # noqa: E402

DF = pd.read_csv(RACINE / "donnees/indicateurs.csv")


def test_donnees_coherentes():
    assert not DF.duplicated(["code", "annee"]).any() and not DF.isna().any().any()
    assert DF[CIBLE].between(1, 400).all() and (DF.revenu_par_personne > 0).all()
    assert DF.filter(like="_pct").apply(lambda c: c.between(0, 100).all()).all()


def test_aucun_pays_partage():
    vus = []
    for app, test in plis(DF):
        assert not set(DF.code.iloc[app]) & set(DF.code.iloc[test])
        vus.extend(test)
    assert sorted(vus) == list(range(len(DF)))


def test_predictions_positives():
    m = construire()["Régression linéaire (Ridge)"].fit(DF[VARIABLES], DF[CIBLE])
    assert (m.predict(DF[VARIABLES]) > 0).all()


def test_mieux_que_la_moyenne():
    p = predire_hors_pays(construire()["Régression linéaire (Ridge)"], DF, plis(DF))
    assert (DF[CIBLE] - p).abs().mean() < 0.6 * (DF[CIBLE] - DF[CIBLE].mean()).abs().mean()


def test_ecarts():
    d = pd.DataFrame({"code": ["a", "a"], "pays": ["A", "A"], "region": ["r", "r"], CIBLE: [110., 90.]})
    e = ecarts_par_pays(d, np.array([80., 80.])).iloc[0]
    assert e.ecart == 20 and e.ecart_relatif_pct == 25


def test_intervalle_contient_l_erreur():
    p = DF[CIBLE] + 5
    assert intervalle_mae(DF, p) == [5.0, 5.0]
