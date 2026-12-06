# ruff: noqa: E501  (gabarits HTML : les longues lignes sont du contenu de diapo)
"""Génère l'animation de `resultats_prevalence_combinaison` (vote, puis agrégation apprise).

Même nuage que `prevalence.py` (mêmes axes, mêmes styles `pv-`), sur les runs qui
combinent plusieurs modèles : le vote à trois lecteurs (clics 1 et 2), puis les points
glissent vers l'agrégation apprise (clic 3). Lit `prevalence_vote_2015.json`, produit
par :
    cd website && uv run python slides/_animations/generer/prevalence_calcul.py \
        "prompts|qwen3-8-27b|2015|vote|vote-logit-formes" \
        > slides/_animations/generer/prevalence_vote_2015.json

Les mots mis en avant et le texte des encadrés ont été choisis sur ces données.

Usage, depuis la racine du dépôt :
    python3 website/slides/_animations/generer/prevalence_combinaison.py
"""

import json
from pathlib import Path

from prevalence import axes, px, py, signe, virgule

ICI = Path(__file__).resolve().parent
SOURCE = "prevalence_vote_2015.json"

#: Fautes manquées par le vote (sous la diagonale), étiquetées au clic 2.
MANQUES = {74: "ce", 27: "certainement"}
#: Fautes inventées par le vote (au-dessus), étiquetées au clic 2.
INVENTEES = {73: "« A »", 17: "« n’ »", 22: "« — »", 53: "« — »"}


def etiquette(x: float, y: float, texte: str, classe: str) -> str:
    """Étiquette à droite du point."""
    return f'<text x="{px(x) + 16:.0f}" y="{py(y) + 8:.0f}" text-anchor="start" class="pv-lab {classe}">{texte}</text>'


def points(vote: list[list], appris: dict[int, list]) -> str:
    """Un groupe SVG par mot ; `--dy` le fait glisser vers sa position « agrégation »."""
    pts = []
    for pos, mot, xe, yv in vote:
        ya = appris[pos][3]
        classes = ["pv-pt"]
        lab = ""
        if pos in MANQUES:
            classes.append("manque")
            lab = etiquette(xe, yv, MANQUES[pos], "l-manque")
        if pos in INVENTEES:
            classes.append("invente")
            lab = etiquette(xe, yv, INVENTEES[pos], "l-invente")
        titre = (
            f"{pos:02d} {mot} : expert {xe:.1f} %, vote {yv:.1f} %, agrégation apprise {ya:.1f} %"
        ).replace(".", ",")
        pts.append(
            f'<g class="{" ".join(classes)}" style="--dy:{py(ya) - py(yv):.1f}px">'
            f"<title>{titre}</title>"
            f'<circle cx="{px(xe):.1f}" cy="{py(yv):.1f}" r="9"/>{lab}</g>'
        )
    return "".join(pts)


def main() -> None:
    """Écrit le fichier partiel de la diapo."""
    d = json.loads((ICI / SOURCE).read_text(encoding="utf-8"))
    (_, v), (_, a) = list(d["runs"].items())
    ecart_max = max(abs(i[3] - i[2]) for i in a["items"])

    svg = (
        '<svg class="pv-svg" viewBox="0 0 1040 700" role="img" '
        'aria-label="Part d’élèves en erreur par mot, expert contre IA combinant plusieurs modèles">'
        + axes()
        + '<g class="pv-pts fragment" data-fragment-index="1">'
        + points(v["items"], {i[0]: i for i in a["items"]})
        + "</g></svg>"
    )
    msg1 = (
        '<div class="pv-msg fragment" data-fragment-index="1">'
        '<span class="t">Vote à trois lecteurs</span>'
        f'Corrélation <b class="c">{virgule(v["r"])}</b>, '
        f"écart moyen de {signe(v['biais'])} point avec l'expert.</div>"
    )
    msg2 = (
        '<div class="pv-msg m2 pv-m2 fragment" data-fragment-index="2">'
        '<span class="t">Mais quelques mots déraillent</span>'
        "« A » majuscule, « n’ » lu « m’ », tirets : des fautes inventées. "
        "<i>ce</i>, <i>certainement</i> : des fautes manquées. "
        "Ces erreurs de lecture se répètent d'une copie à l'autre.</div>"
    )
    r_appris = f"{a['r']:.3f}".replace(".", ",")
    ecart = f"{ecart_max:.1f}".replace(".", ",")
    msg3 = (
        '<div class="pv-msg m3 pv-m3 pv-ok fragment" data-fragment-index="3">'
        '<span class="t">Agrégation apprise : retour sur la diagonale</span>'
        f'Corrélation <b class="c">{r_appris}</b>, écart moyen de {signe(a["biais"])} point. '
        f"Aucun mot à plus de {ecart} points de l'expert.</div>"
    )
    lecture = (
        '<p class="pv-modele">Plusieurs modèles combinés · dictée 2015</p>'
        '<p class="pv-lecture">Un point = un mot de la dictée. '
        "Au-dessus de la diagonale, l'IA voit plus de fautes que l'expert ; "
        "en dessous, moins.</p>"
    )
    html = (
        f'<div class="pv pv-suivi">\n{svg}\n<div class="pv-msgs">\n{lecture}\n'
        f"{msg1}\n{msg2}\n{msg3}\n</div>\n</div>\n"
    )
    corps = "::::{.rehausserContenuAvecTitre}\n\n" + html + "\n::::\n"
    (ICI.parent / "resultats_prevalence_combinaison.qmd").write_text(corps, encoding="utf-8")
    print(f"écrit : resultats_prevalence_combinaison.qmd (r = {v['r']} / {a['r']})")


if __name__ == "__main__":
    main()
