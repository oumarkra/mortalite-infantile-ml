# Mortalité infantile : quels pays font mieux ou moins bien que prévu ?

Un modèle estime la mortalité des enfants de moins de cinq ans à partir de six indicateurs de développement, puis repère les pays qui s'écartent de la valeur attendue.

*Machine learning on development indicators (170 countries, 2000–2009): predicting under-five mortality for unseen countries, explaining the model, and identifying positive and negative outliers.*

![Mortalité observée et attendue](resultats/observe_attendu.png)

## Le problème

Comparer deux pays sur leur seule mortalité infantile dit surtout lequel est le plus riche. Pour un évaluateur, la question utile est différente : à niveau de développement comparable, qui obtient de meilleurs résultats ? Ces pays méritent d'être étudiés de près.

## Méthode

- **Données** : 1 654 observations, 170 pays, de 2000 à 2009.
- **Variables** : revenu, dépenses publiques de santé, années d'école des femmes, accès à l'eau, accès à l'assainissement, population urbaine.
- **Validation par pays** : un pays testé n'apparaît jamais dans l'apprentissage. Sans cela, le modèle reconnaîtrait le pays d'une année sur l'autre et le score serait trompeur.
- **Explication** : importance par permutation, mesurée sur les pays non vus.

## Résultats

Erreur moyenne en décès pour 1 000 naissances, sur des pays jamais vus :

| Modèle | Erreur moyenne | Intervalle à 95 % | R² |
|---|---:|---:|---:|
| Référence : revenu seul | 19,5 | 16,0 à 23,3 | 0,60 |
| Régression linéaire (Ridge) | 16,4 | 13,3 à 20,2 | 0,68 |
| Gradient boosting | 14,6 | 12,1 à 17,2 | 0,78 |
| **Forêt aléatoire** | **13,8** | 11,5 à 16,3 | 0,80 |

L'accès à l'assainissement et à l'eau pèse le plus dans les prédictions, devant le revenu.

![Importance des variables](resultats/importances.png)

**En Afrique subsaharienne :**
- **mieux que prévu** : Cap-Vert, Érythrée, Éthiopie ;
- **moins bien que prévu** : Afrique du Sud, Guinée équatoriale, Angola ;
- **Côte d'Ivoire** : 127 décès observés pour 1 000 naissances en moyenne, contre 98 attendus.

Le détail par pays se trouve dans `resultats/ecarts_par_pays.csv`.

## Utilisation

```bash
pip install -r requirements.txt
python src/analyser.py     # compare les modèles et recrée les graphiques
python -m pytest           # tests
```

Le fichier `donnees/indicateurs.csv` est fourni. Pour le reconstruire depuis la source : `python src/preparer_donnees.py CHEMIN_DU_DEPOT_GAPMINDER`.

## Limites

- **Ces liens ne sont pas des causes.** Une forte importance ne prouve pas qu'agir sur la variable réduirait la mortalité.
- Les données s'arrêtent en 2009, dernière année où les six indicateurs sont disponibles ensemble. Elles ne décrivent pas la situation actuelle.
- Le modèle sous-estime la mortalité en Afrique subsaharienne de 13 décès pour 1 000 naissances en moyenne. Une partie des écarts défavorables de la région, dont celui de la Côte d'Ivoire, vient donc du modèle.
- Il ignore des facteurs majeurs comme le VIH, le paludisme et les conflits.
- Plusieurs indicateurs sont eux-mêmes des estimations statistiques.
- Le meilleur modèle est choisi sur les mêmes plis que ceux qui servent à le noter : son score est légèrement optimiste. Les intervalles de la forêt aléatoire et du gradient boosting se recouvrent largement.

## Données

[Gapminder, Systema Globalis](https://github.com/open-numbers/ddf--gapminder--systema_globalis), licence CC BY 4.0. Tableau recomposé à partir de sept indicateurs.
