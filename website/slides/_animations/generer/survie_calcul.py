r"""Calcule les courbes de survie du nombre d'erreurs par copie pour la diapo.

Même calcul que la figure « courbe de survie » de `website/resultats.qmd` : pour
chaque seuil s, la part de copies qui ont strictement plus de s erreurs, selon
l'expert et selon chaque approche. N'écrit que ces parts agrégées (une valeur par
seuil), aucune donnée par copie.

Usage, depuis `website/` (lecture des prédictions sur S3) :
    uv run python slides/_animations/generer/survie_calcul.py gemma4-26b-moe \
        > slides/_animations/generer/survie_gemma4_2015.json
"""

import json
import sys

sys.path.insert(0, ".")

import _analyse as A  # noqa: E402, N812

modele = sys.argv[1] if len(sys.argv) > 1 else A.MODELE_REFERENCE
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
runs = [r for r in A.runs_de_vue(vues[cle]).values() if "2015" in r.label]
SEUILS = range(0, 61)


def survie(serie) -> list[float]:
    """Part (%) de copies au-dessus de chaque seuil."""
    return [round(float((serie > s).mean() * 100), 2) for s in SEUILS]


sortie = {
    "modele": modele,
    "seuils": list(SEUILS),
    "n_copies": int(len(runs[0].copies)),
    "expert": survie(runs[0].copies["n_erreurs_expert"]),
    "moyenne_expert": round(float(runs[0].copies["n_erreurs_expert"].mean()), 1),
    "approches": {
        r.serie: {
            "survie": survie(r.copies["n_erreurs_modele"]),
            "moyenne": round(float(r.copies["n_erreurs_modele"].mean()), 1),
        }
        for r in runs
    },
}
print(json.dumps(sortie, ensure_ascii=False))
