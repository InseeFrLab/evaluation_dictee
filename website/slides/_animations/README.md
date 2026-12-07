# Animations de `presentation-projet.qmd`

Chaque fichier `<id>.qmd` est le corps d'une diapo animée, inclus dans la présentation
par `{{< include _animations/<id>.qmd >}}`. Le titre, l'en-tête et les notes restent
dans `presentation-projet.qmd` ; les styles sont dans `../css/presentation-projet.css`
(un préfixe de classe par diapo). Le `_` initial empêche Quarto de rendre ces fichiers
comme des pages.

## Fichiers générés (ne pas éditer à la main)

| Fichier                      | Générateur                    | Données                                  |
|------------------------------|-------------------------------|------------------------------------------|
| `contexte_dictee.qmd`        | `generer/contexte.py`         | `generer/donnees_ni.py` (NI 22.37, public) |
| `contexte_resultats.qmd`     | `generer/contexte.py`         | idem                                     |
| `contexte_items.qmd`         | `generer/contexte.py`         | idem                                     |
| `resultats_prevalence.qmd`   | `generer/prevalence.py`       | `generer/prevalence_gemma4_2015.json`    |
| `resultats_survie.qmd`       | `generer/survie.py`           | `generer/survie_gemma4_2015.json`        |
| `resultats_prevalence_combinaison.qmd` | `generer/prevalence_combinaison.py` | `generer/prevalence_vote_2015.json` |
| `resultats_survie_combinaison.qmd`     | `generer/survie_combinaison.py`     | `generer/survie_vote_2015.json`     |

```bash
# depuis la racine du dépôt
python3 website/slides/_animations/generer/contexte.py
python3 website/slides/_animations/generer/prevalence.py
python3 website/slides/_animations/generer/survie.py
python3 website/slides/_animations/generer/prevalence_combinaison.py
python3 website/slides/_animations/generer/survie_combinaison.py

# recalculer les taux par mot (lecture des prédictions sur S3), depuis website/
cd website && uv run python slides/_animations/generer/prevalence_calcul.py gemma4-26b-moe \
    > slides/_animations/generer/prevalence_gemma4_2015.json
cd website && uv run python slides/_animations/generer/survie_calcul.py gemma4-26b-moe \
    > slides/_animations/generer/survie_gemma4_2015.json
# plusieurs modèles combinés (vote, agrégation apprise) : une clé de vue au lieu du modèle
cd website && uv run python slides/_animations/generer/prevalence_calcul.py \
    "prompts|qwen3-8-27b|2015|vote|vote-logit-formes" > slides/_animations/generer/prevalence_vote_2015.json
cd website && uv run python slides/_animations/generer/survie_calcul.py \
    "prompts|qwen3-8-27b|2015|vote|vote-logit-formes" > slides/_animations/generer/survie_vote_2015.json
```

Les JSON ne contiennent que des agrégats (taux par mot, part de copies par seuil), comme les figures
publiées sur la page Résultats du site : aucune donnée par copie. Les chiffres de la
diapo sont figés ; ils ne suivent les nouvelles prédictions que si l'on relance ces
commandes.

Les autres fichiers (`contexte_codage`, `solution_question`, `solution_approches`,
`solution_infra`, `solution_vlm`, `resultats_mesure`) sont écrits à la main.
