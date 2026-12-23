"""Compare les modèles sur des pays jamais vus, explique le meilleur et repère les pays atypiques."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from modeles import CIBLE, LIBELLES, VARIABLES, construire

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLEU = "#1f5fa8"
EN_FRANCAIS = {"South Africa": "Afrique du Sud", "Equatorial Guinea": "Guinée équatoriale", "Ethiopia": "Éthiopie",
               "Eritrea": "Érythrée", "Cape Verde": "Cap-Vert", "Cote d'Ivoire": "Côte d'Ivoire"}


def plis(df, n=10):
    """Découpage par pays : un pays testé n'apparaît jamais dans l'apprentissage."""
    return list(GroupKFold(n, shuffle=True, random_state=42).split(df, groups=df.code))


def predire_hors_pays(modele, df, decoupage):
    p = np.empty(len(df))
    for app, test in decoupage:
        p[test] = clone(modele).fit(df.iloc[app][VARIABLES], df.iloc[app][CIBLE]).predict(df.iloc[test][VARIABLES])
    return p


def intervalle_mae(df, pred, tirages=2000):
    """Intervalle à 95 % de l'erreur moyenne, par tirage de pays entiers."""
    err = (df[CIBLE] - pred).abs().groupby(df.code).mean().to_numpy()
    r = np.random.default_rng(42)
    m = [r.choice(err, len(err)).mean() for _ in range(tirages)]
    return [round(float(v), 1) for v in np.percentile(m, [2.5, 97.5])]


def importances(modele, df, decoupage):
    lignes = []
    for app, test in decoupage:
        m = clone(modele).fit(df.iloc[app][VARIABLES], df.iloc[app][CIBLE])
        r = permutation_importance(m, df.iloc[test][VARIABLES], df.iloc[test][CIBLE],
                                   scoring="neg_mean_absolute_error", n_repeats=10, random_state=42)
        lignes.append(r.importances_mean)
    return pd.Series(np.mean(lignes, axis=0), VARIABLES).sort_values(ascending=False)


def ecarts_par_pays(df, pred):
    d = df.assign(predite=pred)
    g = d.groupby(["code", "pays", "region"])[[CIBLE, "predite"]].mean().reset_index()
    g["ecart"] = g[CIBLE] - g.predite
    g["ecart_relatif_pct"] = 100 * g.ecart / g.predite
    return g.sort_values("ecart_relatif_pct").round(1)


def main():
    df = pd.read_csv("donnees/indicateurs.csv")
    sortie = Path("resultats")
    decoupage = plis(df)
    res, preds = {}, {}
    for nom, m in construire().items():
        p = preds[nom] = predire_hors_pays(m, df, decoupage)
        res[nom] = {"erreur_moyenne": round(mean_absolute_error(df[CIBLE], p), 1),
                    "intervalle_95": intervalle_mae(df, p), "r2": round(r2_score(df[CIBLE], p), 3)}
        print(nom, res[nom])
    meilleur = min(res, key=lambda k: res[k]["erreur_moyenne"])
    imp = importances(construire()[meilleur], df, decoupage)
    ecarts = ecarts_par_pays(df, preds[meilleur])
    ecarts.to_csv(sortie / "ecarts_par_pays.csv", index=False)
    afrique = ecarts[ecarts.region == "sub_saharan_africa"]
    json.dump({"lignes": len(df), "pays": int(df.code.nunique()), "periode": [int(df.annee.min()), int(df.annee.max())],
               "modeles": res, "meilleur": meilleur, "importances": imp.round(2).to_dict(),
               "ecart_moyen_afrique_subsaharienne": round(float(afrique.ecart.mean()), 1),
               "cote_d_ivoire": ecarts[ecarts.code == "civ"].to_dict("records")},
              open(sortie / "resultats.json", "w"), indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    s = imp[::-1]
    ax.barh([LIBELLES[i] for i in s.index], s.values, color=BLEU)
    ax.set_xlabel("Hausse de l'erreur moyenne si la variable est brouillée (décès pour 1 000)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie / "importances.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.6, 6))
    lim = [2, 260]
    for masque, coul, lab in ((ecarts.region != "sub_saharan_africa", "#b8c4d0", "Autres pays"),
                              (ecarts.region == "sub_saharan_africa", BLEU, "Afrique subsaharienne")):
        ax.scatter(ecarts[masque].predite, ecarts[masque][CIBLE], s=22, color=coul, label=lab)
    ax.plot(lim, lim, color="black", lw=0.8)
    for _, l in pd.concat([afrique.head(3), afrique.tail(2)]).iterrows():
        a_gauche = l.ecart > 0
        ax.annotate(EN_FRANCAIS.get(l.pays, l.pays), (l.predite, l[CIBLE]), fontsize=8, xytext=(-6 if a_gauche else 6, 0),
                    ha="right" if a_gauche else "left", va="center", textcoords="offset points")
    for _, l in afrique[afrique.code == "civ"].iterrows():
        ax.scatter(l.predite, l[CIBLE], s=60, color="#e08a1e", zorder=5, label="Côte d'Ivoire")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Mortalité attendue (décès pour 1 000 naissances)",
           ylabel="Mortalité observée (décès pour 1 000 naissances)")
    ax.set_xticks([5, 10, 25, 50, 100, 200], ["5", "10", "25", "50", "100", "200"])
    ax.set_yticks([5, 10, 25, 50, 100, 200], ["5", "10", "25", "50", "100", "200"])
    ax.minorticks_off()
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sortie / "observe_attendu.png", dpi=150)
    print("\nMeilleur :", meilleur, "\n", imp.round(2), "\n", afrique.head(6), "\n", afrique.tail(6), "\n", afrique[afrique.code == "civ"])


if __name__ == "__main__":
    main()
