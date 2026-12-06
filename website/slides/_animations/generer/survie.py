# ruff: noqa: E501  (gabarits HTML : les longues lignes sont du contenu de diapo)
"""Génère l'animation de la diapo `resultats_survie` (courbes de survie animées).

Lit les parts agrégées produites par `survie_calcul.py` et écrit
`website/slides/_animations/resultats_survie.qmd`. Styles (préfixe `sv-`) dans
`slides/css/presentation-projet.css`.

Usage, depuis la racine du dépôt :
    python3 website/slides/_animations/generer/survie.py [survie_gemma4_2015.json]
"""

import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "survie_gemma4_2015.json"

# Zone de tracé dans le repère du SVG (viewBox 1040 × 640) : 0 à 60 erreurs, 0 à 100 %.
X0, X1, Y0, Y1, XMAX = 90, 1010, 560, 20, 60
SEUIL = 25  # « 25 erreurs ou plus » : part de copies au-dessus de 24


def px(s: float) -> float:
    """Abscisse SVG d'un nombre d'erreurs."""
    return X0 + s / XMAX * (X1 - X0)


def py(v: float) -> float:
    """Ordonnée SVG d'une part en %."""
    return Y0 - v / 100 * (Y0 - Y1)


def pct(v: float) -> str:
    """Part arrondie au format français."""
    return f"{v:.1f}".replace(".", ",") + " %"


def chemin(survie: list[float]) -> str:
    """Courbe lissée passant par (k, part des copies avec au moins k erreurs).

    `survie[s]` est la part de copies au-dessus de s, donc avec au moins s + 1 erreurs.
    Interpolation cubique monotone (Fritsch–Carlson) : la courbe reste décroissante,
    sans rebond entre les points.
    """
    xs = [0.0] + [float(s + 1) for s in range(XMAX)]
    ys = [100.0] + list(survie[:XMAX])
    n = len(xs)
    d = [(ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]) for k in range(n - 1)]
    m = (
        [d[0]]
        + [0.0 if d[k - 1] * d[k] <= 0 else (d[k - 1] + d[k]) / 2 for k in range(1, n - 1)]
        + [d[-1]]
    )
    for k in range(n - 1):
        if d[k] == 0:
            m[k] = m[k + 1] = 0.0
            continue
        a, b = m[k] / d[k], m[k + 1] / d[k]
        if a * a + b * b > 9:
            t = 3 / (a * a + b * b) ** 0.5
            m[k], m[k + 1] = t * a * d[k], t * b * d[k]
    pts = [f"M{px(xs[0]):.1f},{py(ys[0]):.1f}"]
    for k in range(n - 1):
        h = xs[k + 1] - xs[k]
        c1 = (px(xs[k] + h / 3), py(ys[k] + m[k] * h / 3))
        c2 = (px(xs[k + 1] - h / 3), py(ys[k + 1] - m[k + 1] * h / 3))
        pts.append(
            f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {px(xs[k + 1]):.1f},{py(ys[k + 1]):.1f}"
        )
    return "".join(pts)


def axes() -> str:
    """Grille, graduations et titres d'axes."""
    g = []
    for v in range(0, 101, 25):
        g.append(f'<line x1="{X0}" y1="{py(v):.0f}" x2="{X1}" y2="{py(v):.0f}" class="sv-grille"/>')
        g.append(
            f'<text x="{X0 - 12}" y="{py(v) + 7:.0f}" class="sv-gradu" text-anchor="end">{v} %</text>'
        )
    for s in range(0, XMAX + 1, 10):
        g.append(
            f'<text x="{px(s):.0f}" y="{Y0 + 30}" class="sv-gradu" text-anchor="middle">{s}</text>'
        )
    g.append(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" class="sv-base"/>')
    g.append(
        f'<text x="{(X0 + X1) / 2:.0f}" y="{Y0 + 68}" class="sv-axe" text-anchor="middle">Nombre d’erreurs sur la copie</text>'
    )
    g.append(
        f'<text transform="translate(24 {(Y0 + Y1) / 2:.0f}) rotate(-90)" class="sv-axe" text-anchor="middle">Part des copies qui en font au moins autant</text>'
    )
    return "".join(g)


def main() -> None:
    """Écrit le fichier partiel de la diapo."""
    d = json.loads((ICI / SOURCE).read_text(encoding="utf-8"))
    exp = d["expert"]
    (_, une), (_, deux) = list(d["approches"].items())
    i = SEUIL - 1
    x25 = px(SEUIL)  # la courbe passe par (25, part des copies avec au moins 25 erreurs)

    def point(v: float, classe: str, frag: int) -> str:
        return (
            f'<g class="sv-pt {classe} fragment" data-fragment-index="{frag}">'
            f'<circle cx="{x25:.1f}" cy="{py(v):.1f}" r="11"/>'
            f'<text x="{x25 + 20:.1f}" y="{py(v) + 8:.1f}">{pct(v)}</text></g>'
        )

    svg = (
        '<svg class="sv-svg" viewBox="0 0 1040 640" role="img" aria-label="Part des copies au-dessus de chaque nombre d’erreurs, expert et IA">'
        + axes()
        + f'<line x1="{x25:.1f}" y1="{Y1}" x2="{x25:.1f}" y2="{Y0}" class="sv-seuil fragment" data-fragment-index="4"/>'
        + f'<text x="{x25:.1f}" y="{Y1 - 2}" class="sv-seuil-t fragment" data-fragment-index="4" text-anchor="middle">25 erreurs ou plus</text>'
        + f'<path d="{chemin(deux["survie"])}" pathLength="1" class="sv-courbe deux fragment" data-fragment-index="3"/>'
        + f'<path d="{chemin(une["survie"])}" pathLength="1" class="sv-courbe une fragment" data-fragment-index="2"/>'
        + f'<path d="{chemin(exp)}" pathLength="1" class="sv-courbe exp fragment" data-fragment-index="1"/>'
        + point(deux["survie"][i], "deux", 4)
        + point(exp[i], "exp", 4)
        + point(une["survie"][i], "une", 4)
        + "</svg>"
    )
    m = d["moyenne_expert"]
    n_copies = f"{d['n_copies']:,}".replace(",", "\u202f")  # espace fine insécable
    fr = lambda v: f"{v:.1f}".replace(".", ",")  # noqa: E731
    msgs = (
        f'<div class="sv-msg exp fragment" data-fragment-index="1"><span class="t">L’expert</span>'
        f"{fr(m)} erreurs en moyenne. La courbe se lit : « {pct(exp[14])} des élèves font 15 erreurs ou plus ».</div>\n"
        f'<div class="sv-msg une fragment" data-fragment-index="2"><span class="t">IA en une étape</span>'
        f"{fr(une['moyenne'])} erreurs en moyenne : la courbe suit celle de l’expert, un peu en dessous. Elle laisse passer des fautes.</div>\n"
        f'<div class="sv-msg deux fragment" data-fragment-index="3"><span class="t">IA en deux étapes</span>'
        f"{fr(deux['moyenne'])} erreurs en moyenne : presque deux fois trop. Toute la courbe est décalée vers la droite.</div>\n"
        f'<div class="sv-msg cle fragment" data-fragment-index="4"><span class="t">Élèves à 25 erreurs ou plus</span>'
        f'<span class="sv-trio"><b class="exp">{pct(exp[i])}</b> selon l’expert<b class="une">{pct(une["survie"][i])}</b> en une étape'
        f'<b class="deux">{pct(deux["survie"][i])}</b> en deux étapes</span></div>\n'
    )
    html = (
        f'<div class="sv">\n{svg}\n<div class="sv-msgs">\n'
        f'<p class="sv-lecture">La courbe qui sert au pilotage : combien d’élèves font plus de tant d’erreurs ? Gemma 4, {n_copies} copies 2015.</p>\n'
        + msgs
        + "</div>\n</div>\n"
    )
    corps = "::::{.rehausserContenuAvecTitre}\n\n```{=html}\n" + html + "```\n\n::::\n"
    (ICI.parent / "resultats_survie.qmd").write_text(corps, encoding="utf-8")
    print("écrit : resultats_survie.qmd")


if __name__ == "__main__":
    main()
