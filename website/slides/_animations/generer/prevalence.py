# ruff: noqa: E501  (gabarits HTML : les longues lignes sont du contenu de diapo)
"""Génère l'animation de la diapo `resultats_prevalence` (nuage SVG animé).

Lit les taux agrégés par mot produits par `prevalence_calcul.py` et écrit
`website/slides/_animations/resultats_prevalence.qmd`. Les styles (préfixe `pv-`) sont
dans `slides/css/presentation-projet.css`.

Les mots mis en avant (`MANQUES`, `PONCTUATION`) et le texte des encadrés ont été
choisis pour Gemma 4 sur les copies 2015 : à relire si l'on change de données.

Usage, depuis la racine du dépôt :
    python3 website/slides/_animations/generer/prevalence.py [prevalence_gemma4_2015.json]
"""

import json
import re
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "prevalence_gemma4_2015.json"

# Zone de tracé dans le repère du SVG (viewBox 1040 × 700), axes de 0 à 90 %.
X0, X1, Y0, Y1, MAXI = 90, 1010, 610, 20, 90.0

#: Fautes manquées en une passe, étiquetées au clic 2.
MANQUES = {74: "ce", 70: "aussitôt", 27: "certainement", 46: "arriver"}
#: Signes de ponctuation étiquetés au clic 3 (deux étapes).
PONCTUATION = {42: "« , »", 53: "« — »", 22: "« — »", 83: "« . »"}
#: Étiquettes placées à gauche du point pour éviter les chevauchements.
A_GAUCHE = {74, 83, 22}


def px(v: float) -> float:
    """Abscisse SVG d'un taux en %."""
    return X0 + v / MAXI * (X1 - X0)


def py(v: float) -> float:
    """Ordonnée SVG d'un taux en %."""
    return Y0 - v / MAXI * (Y0 - Y1)


def est_ponctuation(mot: str) -> bool:
    """Vrai pour un signe de ponctuation (aucune lettre)."""
    return not re.search(r"\w", mot)


def signe(v: float) -> str:
    """Écart signé au format français (« +15,0 », « −1,9 »)."""
    return f"{v:+.1f}".replace(".", ",").replace("-", "−")


def virgule(v: float) -> str:
    """Corrélation à deux décimales, au format français."""
    return f"{v:.2f}".replace(".", ",")


def ecart_moyen(items: list[list]) -> float:
    """Écart moyen IA − expert, en points."""
    return sum(i[3] - i[2] for i in items) / len(items)


def etiquette(pos: int, x: float, y: float, texte: str, classe: str) -> str:
    """Étiquette d'un point, à droite ou à gauche."""
    gauche = pos in A_GAUCHE
    dx, ancre = (-16, "end") if gauche else (16, "start")
    return (
        f'<text x="{px(x) + dx:.0f}" y="{py(y) + 8:.0f}" text-anchor="{ancre}" '
        f'class="pv-lab {classe}">{texte}</text>'
    )


def axes() -> str:
    """Grille, graduations, diagonale et titres d'axes."""
    g = []
    for v in range(0, 91, 20):
        g.append(f'<line x1="{px(v):.0f}" y1="{Y0}" x2="{px(v):.0f}" y2="{Y1}" class="pv-grille"/>')
        g.append(f'<line x1="{X0}" y1="{py(v):.0f}" x2="{X1}" y2="{py(v):.0f}" class="pv-grille"/>')
        g.append(
            f'<text x="{px(v):.0f}" y="{Y0 + 30}" class="pv-gradu" text-anchor="middle">{v} %</text>'
        )
        g.append(
            f'<text x="{X0 - 12}" y="{py(v) + 7:.0f}" class="pv-gradu" text-anchor="end">{v} %</text>'
        )
    g.append(
        f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(88):.0f}" y2="{py(88):.0f}" class="pv-diag"/>'
    )
    g.append(
        f'<text x="{px(80):.0f}" y="{py(84):.0f}" class="pv-diag-t" text-anchor="end">'
        "même avis que l’expert</text>"
    )
    g.append(
        f'<text x="{(X0 + X1) / 2:.0f}" y="{Y0 + 68}" class="pv-axe" text-anchor="middle">'
        "Part d’élèves en erreur selon l’expert</text>"
    )
    g.append(
        f'<text transform="translate(26 {(Y0 + Y1) / 2:.0f}) rotate(-90)" class="pv-axe" '
        'text-anchor="middle">… selon l’IA</text>'
    )
    return "".join(g)


def points(une_passe: list[list], deux_etapes: dict[int, list]) -> str:
    """Un groupe SVG par mot ; `--dy` le fait glisser vers sa position « deux étapes »."""
    pts = []
    for pos, mot, xe, ye in une_passe:
        yt = deux_etapes[pos][3]
        classes = ["pv-pt"]
        if pos in MANQUES:
            classes.append("manque")
        if est_ponctuation(mot):
            classes.append("ponct")
        titre = (
            f"{pos:02d} {mot} : expert {xe:.1f} %, IA une passe {ye:.1f} %, "
            f"IA deux étapes {yt:.1f} %"
        ).replace(".", ",")
        lab = ""
        if pos in MANQUES:
            lab += etiquette(pos, xe, ye, MANQUES[pos], "l-manque")
        if pos in PONCTUATION:
            lab += etiquette(pos, xe, ye, PONCTUATION[pos], "l-ponct")
        pts.append(
            f'<g class="{" ".join(classes)}" style="--dy:{py(yt) - py(ye):.1f}px">'
            f"<title>{titre}</title>"
            f'<circle cx="{px(xe):.1f}" cy="{py(ye):.1f}" r="9"/>{lab}</g>'
        )
    return "".join(pts)


def main() -> None:
    """Écrit le fichier partiel de la diapo."""
    d = json.loads((ICI / SOURCE).read_text(encoding="utf-8"))
    (_, e), (_, t) = list(d["runs"].items())
    ponct = [i for i in t["items"] if est_ponctuation(i[1])]
    mots = [i for i in t["items"] if not est_ponctuation(i[1])]

    svg = (
        '<svg class="pv-svg" viewBox="0 0 1040 700" role="img" '
        'aria-label="Part d’élèves en erreur par mot, expert contre IA">'
        + axes()
        + '<g class="pv-pts fragment" data-fragment-index="1">'
        + points(e["items"], {i[0]: i for i in t["items"]})
        + "</g></svg>"
    )
    msg1 = (
        '<div class="pv-msg fragment" data-fragment-index="1">'
        '<span class="t">Une passe : la difficulté est bien restituée</span>'
        f'Corrélation <b class="c">{virgule(e["r"])}</b>, '
        f"écart moyen de {signe(e['biais'])} point avec l'expert.</div>"
    )
    msg2 = (
        '<div class="pv-msg m2 pv-m2 fragment" data-fragment-index="2">'
        '<span class="t">Mais des fautes passent inaperçues</span>'
        "Sur <i>ce</i>, <i>aussitôt</i>, <i>certainement</i>, <i>arriver</i>, "
        "l'IA voit 20 à 30 points de fautes en moins : elle corrige en lisant.</div>"
    )
    msg3 = (
        '<div class="pv-msg m3 pv-m3 fragment" data-fragment-index="3">'
        '<span class="t">Deux étapes : des fautes inventées</span>'
        f'Corrélation {virgule(t["r"])}, <b class="c">{signe(t["biais"])} points</b> en moyenne. '
        f"Surtout sur la ponctuation : {signe(ecart_moyen(ponct))} points, "
        f"contre {signe(ecart_moyen(mots))} sur les mots.</div>"
    )
    lecture = (
        '<p class="pv-modele">Modèle : <b>Gemma 4</b> · dictée 2015</p>'
        '<p class="pv-lecture">Un point = un mot de la dictée. '
        "Au-dessus de la diagonale, l'IA voit plus de fautes que l'expert ; "
        "en dessous, moins.</p>"
    )
    html = (
        f'<div class="pv">\n{svg}\n<div class="pv-msgs">\n{lecture}\n'
        f"{msg1}\n{msg2}\n{msg3}\n</div>\n</div>\n"
    )
    corps = "::::{.rehausserContenuAvecTitre}\n\n" + html + "\n::::\n"
    (ICI.parent / "resultats_prevalence.qmd").write_text(corps, encoding="utf-8")
    print(f"écrit : resultats_prevalence.qmd (r = {e['r']} / {t['r']})")


if __name__ == "__main__":
    main()
