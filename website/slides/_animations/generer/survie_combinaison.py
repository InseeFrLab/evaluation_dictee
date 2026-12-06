# ruff: noqa: E501  (gabarits HTML : les longues lignes sont du contenu de diapo)
"""Génère l'animation de `resultats_survie_combinaison` (vote, puis agrégation apprise).

Mêmes courbes que `survie.py` (mêmes axes, mêmes styles `sv-`), sur les runs qui
combinent plusieurs modèles. Lit `survie_vote_2015.json`, produit par :
    cd website && uv run python slides/_animations/generer/survie_calcul.py \
        "prompts|qwen3-8-27b|2015|vote|vote-logit-formes" \
        > slides/_animations/generer/survie_vote_2015.json

Usage, depuis la racine du dépôt :
    python3 website/slides/_animations/generer/survie_combinaison.py
"""

import json
from pathlib import Path

from survie import SEUIL, axes, chemin, pct, px, py

ICI = Path(__file__).resolve().parent
SOURCE = "survie_vote_2015.json"


def fr(v: float) -> str:
    """Nombre à une décimale, au format français."""
    return f"{v:.1f}".replace(".", ",")


def main() -> None:
    """Écrit le fichier partiel de la diapo."""
    d = json.loads((ICI / SOURCE).read_text(encoding="utf-8"))
    exp = d["expert"]
    (_, vote), (_, appris) = list(d["approches"].items())
    i = SEUIL - 1
    x25 = px(SEUIL)

    def point(v: float, classe: str) -> str:
        return (
            f'<g class="sv-pt {classe} fragment" data-fragment-index="4">'
            f'<circle cx="{x25:.1f}" cy="{py(v):.1f}" r="11"/>'
            f'<text x="{x25 + 20:.1f}" y="{py(v) + 8:.1f}">{pct(v)}</text></g>'
        )

    svg = (
        '<svg class="sv-svg" viewBox="0 0 1040 640" role="img" aria-label="Part des copies au-dessus de chaque nombre d’erreurs, expert et IA combinant plusieurs modèles">'
        + axes()
        + f'<line x1="{x25:.1f}" y1="20" x2="{x25:.1f}" y2="560" class="sv-seuil fragment" data-fragment-index="4"/>'
        + f'<text x="{x25:.1f}" y="18" class="sv-seuil-t fragment" data-fragment-index="4" text-anchor="middle">25 erreurs ou plus</text>'
        + f'<path d="{chemin(vote["survie"])}" pathLength="1" class="sv-courbe vote fragment" data-fragment-index="2"/>'
        + f'<path d="{chemin(appris["survie"])}" pathLength="1" class="sv-courbe agr fragment" data-fragment-index="3"/>'
        + f'<path d="{chemin(exp)}" pathLength="1" class="sv-courbe exp fragment" data-fragment-index="1"/>'
        + point(vote["survie"][i], "vote")
        + point(exp[i], "exp")
        + point(appris["survie"][i], "agr")
        + "</svg>"
    )
    n_copies = f"{d['n_copies']:,}".replace(",", " ")  # espace fine insécable
    msgs = (
        f'<div class="sv-msg exp fragment" data-fragment-index="1"><span class="t">L’expert</span>'
        f"{fr(d['moyenne_expert'])} erreurs en moyenne ; {pct(exp[14])} des élèves font 15 erreurs ou plus.</div>\n"
        f'<div class="sv-msg vote fragment" data-fragment-index="2"><span class="t">Vote à trois lecteurs</span>'
        f"{fr(vote['moyenne'])} erreurs en moyenne : la courbe colle à celle de l’expert, un peu au-dessus.</div>\n"
        f'<div class="sv-msg agr fragment" data-fragment-index="3"><span class="t">Agrégation apprise</span>'
        f"{fr(appris['moyenne'])} erreurs en moyenne : un peu en dessous, elle laisse passer quelques fautes.</div>\n"
        f'<div class="sv-msg cle fragment" data-fragment-index="4"><span class="t">Élèves à 25 erreurs ou plus</span>'
        f'<span class="sv-trio"><b class="exp">{pct(exp[i])}</b> selon l’expert<b class="vote">{pct(vote["survie"][i])}</b> avec le vote'
        f'<b class="agr">{pct(appris["survie"][i])}</b> avec l’agrégation apprise</span></div>\n'
    )
    html = (
        f'<div class="sv">\n{svg}\n<div class="sv-msgs">\n'
        f'<p class="pv-modele">Plusieurs modèles combinés · dictée 2015</p>\n'
        f'<p class="sv-lecture">Combien d’élèves font plus de tant d’erreurs ? {n_copies} copies.</p>\n'
        + msgs
        + "</div>\n</div>\n"
    )
    corps = "::::{.rehausserContenuAvecTitre}\n\n```{=html}\n" + html + "```\n\n::::\n"
    (ICI.parent / "resultats_survie_combinaison.qmd").write_text(corps, encoding="utf-8")
    print("écrit : resultats_survie_combinaison.qmd")


if __name__ == "__main__":
    main()
