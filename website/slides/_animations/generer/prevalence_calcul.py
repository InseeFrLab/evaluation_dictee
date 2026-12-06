r"""Calcule les taux d'erreur par mot (expert, IA une passe, IA deux étapes) pour la diapo.

Même calcul que la figure « prévalence par item » de `website/resultats.qmd`
(`_analyse.prevalence_par_item`), sur les prédictions exportées. N'écrit que des taux
agrégés par mot (83 lignes par approche), aucune donnée par copie.

Usage, depuis `website/` (lecture des prédictions sur S3) :
    uv run python slides/_animations/generer/prevalence_calcul.py gemma4-26b-moe \
        > slides/_animations/generer/prevalence_gemma4_2015.json
"""

import json
import sys

sys.path.insert(0, ".")

import _analyse as A  # noqa: E402, N812
from scipy import stats as scistats  # noqa: E402

modele = sys.argv[1] if len(sys.argv) > 1 else A.MODELE_REFERENCE
_, MOTS, RANGS = A.charger_grille()
vues = {v.cle: v for v in A.vues_possibles()}
# Argument : un modèle (vue « années », prompt de référence) ou une clé de vue complète,
# par exemple « prompts|qwen3-8-27b|2015|vote|vote-logit-formes » (vote et agrégation).
cle = (
    modele
    if "|" in modele
    else next(
        c
        for c, v in vues.items()
        if v.mode == "annees" and v.modele == modele and v.configs[0][1] == A.PROMPT_REFERENCE
    )
)
sortie = {}
for r in [r for r in A.runs_de_vue(vues[cle]).values() if "2015" in r.label]:
    prev = A.prevalence_par_item(r.df, MOTS, RANGS)
    x, y = prev["pct_expert"].values, prev["pct_modele"].values
    sortie[r.label] = {
        "serie": r.serie,
        "r": round(scistats.linregress(x, y).rvalue, 3),
        "biais": round(float((y - x).mean()), 1),
        "items": [
            [int(lg.position), lg.mot_attendu, round(lg.pct_expert, 1), round(lg.pct_modele, 1)]
            for lg in prev.itertuples()
        ],
    }
print(json.dumps({"vue": cle, "modele": modele, "runs": sortie}, ensure_ascii=False))
