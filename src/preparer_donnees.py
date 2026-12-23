"""Assemble les indicateurs Gapminder en un seul tableau (un pays et une année par ligne)."""
import argparse
from pathlib import Path

import pandas as pd

INDICATEURS = {
    "under_five_mortality_from_cme_per_1000_born": "mortalite_moins_5_ans",
    "income_per_person_long_series": "revenu_par_personne",
    "mean_years_in_school_women_25_years_and_older": "annees_ecole_femmes",
    "at_least_basic_water_source_overall_access_percent": "acces_eau_pct",
    "at_least_basic_sanitation_overall_access_percent": "acces_assainissement_pct",
    "urban_population_percent_of_total": "population_urbaine_pct",
    "government_health_spending_per_person_international_dollar": "depenses_sante_publiques",
}
PERIODE = (2000, 2009)


def assembler(depot):
    depot = Path(depot)
    table = None
    for source, nom in INDICATEURS.items():
        d = pd.read_csv(depot / f"countries-etc-datapoints/ddf--datapoints--{source}--by--geo--time.csv")
        d = d.rename(columns={source: nom, "geo": "code", "time": "annee"})
        table = d if table is None else table.merge(d, on=["code", "annee"], how="outer")
    pays = pd.read_csv(depot / "ddf--entities--geo--country.csv")
    pays = pays.rename(columns={"country": "code", "name": "pays", "world_6region": "region"})
    table = table.merge(pays[["code", "pays", "region"]], on="code", how="inner")
    table = table[table.annee.between(*PERIODE)].dropna()
    colonnes = ["code", "pays", "region", "annee", *INDICATEURS.values()]
    return table[colonnes].sort_values(["code", "annee"]).reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depot", help="copie locale de open-numbers/ddf--gapminder--systema_globalis")
    p.add_argument("--sortie", default="donnees/indicateurs.csv")
    a = p.parse_args()
    t = assembler(a.depot)
    t.to_csv(a.sortie, index=False)
    print(f"{len(t)} lignes, {t.code.nunique()} pays, {t.annee.min()}-{t.annee.max()}")
