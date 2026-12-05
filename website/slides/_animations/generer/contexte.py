# ruff: noqa: E501  (gabarits HTML : les longues lignes sont du contenu de diapo)
"""Génère les animations des trois diapos « contexte » à partir de la NI 22.37.

Écrit `contexte_dictee.qmd`, `contexte_resultats.qmd` et `contexte_items.qmd` dans
`website/slides/_animations/`. Seul le corps des diapos est généré : titres, notes et
styles (`slides/css/presentation-projet.css`) restent écrits à la main.

Usage, depuis la racine du dépôt :
    python3 website/slides/_animations/generer/contexte.py
"""

import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from donnees_ni import ANNEES, FIG1, MOYENNES, PHRASES  # noqa: E402

SORTIE = ICI.parent


def fr(x: float, d: int = 1) -> str:
    """Nombre au format français."""
    return f"{x:.{d}f}".replace(".", ",")


# Contrôle : la somme des taux d'erreur par item redonne le nombre moyen d'erreurs publié.
for k, a in enumerate(ANNEES):
    tot = sum(100 - it[k + 1] for p in PHRASES for it in p) / 100
    print(f"{a} : somme des erreurs par item {tot:.1f} / moyenne publiée {MOYENNES[k]}")

# Échelle jaune -> rouge (part d'élèves en erreur, en %). Le dégradé de la légende
# (`.ht-gradient` dans la feuille de style) reprend ces arrêts.
ARRETS = [
    (0, (255, 250, 222)),
    (5, (255, 238, 158)),
    (15, (254, 210, 102)),
    (30, (253, 141, 60)),
    (45, (240, 59, 32)),
    (65, (189, 0, 38)),
    (85, (110, 0, 30)),
]


def couleur(e: float) -> str:
    """Couleur de l'échelle pour un taux d'erreur `e` (en %)."""
    for (x0, c0), (x1, c1) in zip(ARRETS, ARRETS[1:], strict=False):
        if e <= x1:
            t = (e - x0) / (x1 - x0)
            return "#" + "".join(
                f"{round(a + (b - a) * t):02X}" for a, b in zip(c0, c1, strict=True)
            )
    return "#" + "".join(f"{c:02X}" for c in ARRETS[-1][1])


PONCT = {".", ",", "!", "?"}
LETTRES = "abcd"


def corps(html: str) -> str:
    """Enveloppe le HTML d'une animation comme le reste des diapos."""
    return "::::{.rehausserContenuAvecTitre}\n\n```{=html}\n" + html + "```\n\n::::\n"


# ---------- Diapo 1 : l'exercice ----------
def texte_plain() -> list[str]:
    """Le texte de la dictée, un paragraphe par phrase de la NI."""
    paras = []
    for p in PHRASES:
        s = ""
        for i, (m, *_) in enumerate(p):
            if i == 0:
                s += "— " if m == "-" else m
                continue
            prev = p[i - 1][0]
            if m in {".", ","}:
                s += m
            elif m in {"!", "?"}:
                s += "\u202f" + m  # espace fine insécable, typographie française
            elif prev.endswith("'") or prev == "-":
                s += m
            else:
                s += " " + m
        paras.append(s.replace("—", "— ").replace("—  ", "— "))
    return paras


d1 = [
    '<div class="ex-grille">\n  <div class="ex-texte">\n    <div class="t">Le texte dicté</div>\n'
]
for s in texte_plain():
    d1.append(f"    <p>{s}</p>\n")
d1.append("""  </div>
  <div class="ex-cote">
    <div class="ex-chiffres">
      <div><b>67</b>mots</div><div><b>16</b>signes de ponctuation</div><div><b>83</b>items codés</div>
    </div>
    <div class="fragment fade-up"><b>Le même texte</b>, dicté à l'identique à des élèves de CM2 en <b>1987, 2007, 2015 et 2021</b>.</div>
    <div class="fragment fade-up"><b>Ce qu'il mesure</b> : l'orthographe des mots usuels et surtout les <b>règles d'accord</b> (sujet-verbe, groupe nominal, participe passé). Pas de difficulté de vocabulaire, mais des chaînes d'accords à tenir tout au long du texte.</div>
    <div class="fragment fade-up"><b>La finalité</b> : suivre dans le temps le niveau en orthographe des élèves en fin d'école primaire.</div>
  </div>
</div>
""")

# ---------- Diapo 2 : la distribution du nombre d'erreurs ----------
TRANCHES = ["0 à 2", "3 à 5", "6 à 10", "11 à 14", "15 à 24", "25 et plus"]
TEINTES = {1987: "#C3C3FA", 2007: "#8B8BF3", 2015: "#4848D0", 2021: "#000091"}
YMAX = 40  # % des élèves en haut de l'axe ; la hauteur de la zone est dans la feuille de style


def tranches(a: int) -> list[float]:
    """Part d'élèves par tranche d'erreurs, déduite des cumuls de la figure 1."""
    l2, l5, l10, g15, g25 = FIG1[a]
    return [l2, l5 - l2, l10 - l5, 100 - l10 - g15, g15 - g25, g25]


d2 = [
    """<div class="di-grille">
  <div class="di-carte">
    <div class="di-titre">Répartition des élèves selon le nombre d'erreurs</div>
    <div class="di-sous">en % des élèves, sur 83 items ; chaque clic ajoute une année</div>
    <div class="di-legende">
"""
]
for k, a in enumerate(ANNEES):
    cls = "" if k == 0 else f' class="fragment" data-fragment-index="{k}"'
    d2.append(f'      <span{cls}><i style="background:{TEINTES[a]}"></i>{a}</span>\n')
d2.append('    </div>\n    <div class="di-zone">\n')
for v in range(0, YMAX + 1, 10):
    d2.append(
        f'      <div class="di-grid" style="bottom:{v / YMAX * 100:.1f}%"><em>{v} %</em></div>\n'
    )
d2.append('      <div class="di-groupes">\n')
for j, t in enumerate(TRANCHES):
    d2.append('        <div class="di-groupe">')
    for k, a in enumerate(ANNEES):
        v = tranches(a)[j]
        frag = "" if k == 0 else f' fragment" data-fragment-index="{k}'
        d2.append(
            f'<div class="di-barre{frag}" style="height:{v / YMAX * 100:.1f}%;background:{TEINTES[a]}" title="{a}, {t} erreurs : {fr(v)} % des élèves"></div>'
        )
    d2.append("</div>\n")
d2.append('      </div>\n    </div>\n    <div class="di-axe">')
for t in TRANCHES:
    d2.append(f"<span>{t}<small>erreurs</small></span>")
d2.append("""</div>
  </div>
  <div class="di-tuiles">
""")
for k, a in enumerate(ANNEES):
    cls = " proj" if a == 2015 else ""
    frag = "" if k == 0 else f' fragment" data-fragment-index="{k}'
    note = " · nos copies" if a == 2015 else ""
    d2.append(
        f'    <div class="di-tuile{cls}{frag}"><b>{fr(MOYENNES[k])}</b>erreurs en moyenne en {a}{note}</div>\n'
    )
d2.append("""    <div class="di-choc fragment fade-up" data-fragment-index="4"><b>27,5 %</b>des élèves font 25 erreurs ou plus en 2021, contre 6,9 % en 1987 : quatre fois plus.</div>
  </div>
</div>
<div class="di-source">Source : DEPP, enquête Orthographe 1987, 2007, 2015, 2021, Note d'Information n° 22.37 (décembre 2022), figures 1 et 4. Tranches déduites de la figure 1. Champ : France métropolitaine, élèves de CM2, secteur public.</div>
""")

# ---------- Diapo 3 : la dictée colorée par taux d'erreur ----------
# Un marqueur invisible par année (fragment) ; la feuille de style change les couleurs
# avec `.ht:has(.m<année>.visible)`. Chaque mot porte ses quatre couleurs en variables.
d3 = ['<div class="ht">\n']
for k, a in enumerate(ANNEES[1:], start=1):
    d3.append(f'  <span class="ht-m m{a} fragment" data-fragment-index="{k}"></span>\n')
d3.append('  <div class="ht-barre">\n    <div class="ht-annee">')
for a in ANNEES:
    d3.append(f'<span class="y{a}">{a}</span>')
d3.append('</div>\n  </div>\n  <div class="ht-texte">\n')
for p in PHRASES:
    d3.append("    <p>")
    for m, *taux in p:
        err = [100 - t for t in taux]
        vars_ = []
        for k, e in enumerate(err):
            L = LETTRES[k]
            vars_.append(
                f"--{L}:{couleur(e)};--t{L}:{'#fff' if e >= 40 else '#161616'};--p{L}:'{fr(e, 0)} %'"
            )
        cls = "it"
        if m in PONCT:
            cls += " p"
        if m.endswith("'") or m == "-":
            cls += " e"
        aff = "—" if m == "-" else m
        d3.append(f'<span class="{cls}" style="{";".join(vars_)}"><span>{aff}</span></span>')
    d3.append("</p>\n")
d3.append("""  </div>
  <div class="ht-legende"><span>Part d'élèves qui se trompent :</span>
    <div><div class="ht-gradient"></div><div class="ht-echelle"><span>0 %</span><span>25 %</span><span>50 %</span><span>85 %</span></div></div>
    <span style="margin-left:auto;font-size:15px;color:#666">Source : DEPP, Note d'Information n° 22.37, figure 3. CM2, secteur public, France métropolitaine.</span>
  </div>
</div>
""")

for nom, morceaux in [("contexte_dictee", d1), ("contexte_resultats", d2), ("contexte_items", d3)]:
    (SORTIE / f"{nom}.qmd").write_text(corps("".join(morceaux)), encoding="utf-8")
    print(f"écrit : {nom}.qmd")
