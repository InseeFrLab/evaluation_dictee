"""Agrégation apprise des trois lecteurs, comparée au vote majoritaire.

Pour chaque item de la dictée, un modèle donne la probabilité que l'item soit
correct (1), fautif (9) ou absent (0) à partir des codes des trois lecteurs et
d'autres variables :

- la copie (taux de non-unanimité, taux de 9 et de 0 vus par chaque lecteur) ;
- les items voisins (nombre de lecteurs qui y voient une faute ou une absence) ;
- la forme lue par chaque lecteur (option `--formes`) : classe de la lecture
  (identique, faute connue de la grille, casse, accent, apostrophe, vide, autre),
  distance à l'attendu, accord des lecteurs sur la forme, et formes les plus
  fréquentes de l'item (« m' » pour « n' »).

Quatre modes :

- **validation croisée** (défaut) : par copie, sur un seul corpus ;
- **transposition** (`--cible`) : apprendre sur le corpus source et/ou sur quelques
  copies corrigées du corpus cible, évaluer sur le reste de la cible, et comparer
  l'évolution du taux de faute (réelle et estimée) ;
- **enregistrement** (`--sauver`) : apprendre tous les modèles sur tout le corpus
  source et les enregistrer (pickle, à garder dans `data/`) ;
- **application** (`--appliquer`) : prédire un autre corpus, corrigé ou non, avec les
  modèles enregistrés ; indicateurs si le code expert existe, export avec `--export`.

N'imprime que des agrégats : aucune transcription ni code d'élève n'est écrit.

Usage :
    python scripts/agregation_apprise.py --predictions <JSONL vote 2015> [--formes]
    python scripts/agregation_apprise.py --predictions <JSONL 2015> \
        --cible <JSONL vote 2021> --formes
    python scripts/agregation_apprise.py --predictions <JSONL 2015> --formes \
        --sauver data/models/agregation_apprise_2015.pkl
    python scripts/agregation_apprise.py --predictions <JSONL vote 2021> \
        --appliquer data/models/agregation_apprise_2015.pkl [--export data/processed]
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import pickle
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

from evaluation_dictee.data.grid import GridItem, load_grid
from evaluation_dictee.pipeline.alignement_local import aligner, tokeniser

CODES = ["1", "9", "0"]
LECTEURS = ["q27", "gem", "q35"]  # ordre de codes_lecteurs : model puis extra_readers
CLASSES = ["identique", "connue", "casse", "accent", "apostrophe", "vide", "autre", "na"]
N_FORMES_FREQ = 6  # formes fréquentes retenues par item (hors forme attendue)
MIN_FORMES_FREQ = 15  # occurrences minimales dans l'apprentissage


# ─── Chargement ──────────────────────────────────────────────────────────────
def _sans_accent(s: str) -> str:
    d = unicodedata.normalize("NFD", s)
    return "".join(c for c in d if unicodedata.category(c) != "Mn")


def classe_lecture(lu: str | None, it: GridItem) -> str:
    """Classe de la forme lue, comparée à la forme attendue et aux fautes de la grille."""
    if lu is None:
        return "na"
    lu = lu.replace("’", "'").strip()
    att = it.attendu
    if not lu:
        return "vide"
    if lu == att:
        return "identique"
    if lu in (*it.ex_lexicale, *it.ex_grammaticale, *it.ex_les_deux):
        return "connue"
    if lu.lower() == att.lower():
        return "casse"
    if _sans_accent(lu).lower() == _sans_accent(att).lower():
        return "accent"
    if lu.replace("'", "") == att.replace("'", ""):
        return "apostrophe"
    return "autre"


def distance(lu: str | None, att: str) -> float:
    """1 − ressemblance (difflib) entre la forme lue et l'attendue ; 1 si vide."""
    if not lu:
        return 1.0
    return 1 - difflib.SequenceMatcher(None, lu.lower(), att.lower()).ratio()


def _aligner(tache: tuple) -> tuple[tuple[str, int], dict[str, str]]:
    cid, j, t, its = tache
    return (cid, j), aligner(tokeniser(t), its).ecrits()


def charger(path: str, grid_path: str, formes: bool, sans_expert: bool = False) -> pd.DataFrame:
    """Une ligne par item évaluable : codes des lecteurs, vote, code expert, formes lues.

    `sans_expert` garde aussi les items sans code expert (corpus non corrigé, pour
    appliquer un modèle enregistré) : leur `y` vaut "".
    """
    grid = load_grid(grid_path)
    par_id = {it.item_id: it for it in grid.items}
    pos = {it.item_id: i for i, it in enumerate(grid.items)}
    par_cle: dict = {}
    trans: dict[str, list] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            par_cle[(r["copy_id"], r["item_id"])] = r
            if formes:
                trans[r["copy_id"]] = r.get("transcriptions_lecteurs") or [None] * 3

    # Formes lues : chaque transcription est réalignée sur les items de la copie
    # (≈ 0,16 s par alignement : en parallèle, puis mis en cache à côté du JSONL,
    # sur le SSP Cloud, dans data/ qui n'est jamais versionné).
    lues: dict[tuple[str, int], dict[str, str]] = {}
    if formes:
        cache = Path(path + ".formes_lues.pkl")
        st = os.stat(path)
        signature = (st.st_size, st.st_mtime_ns)
        if cache.exists():
            with open(cache, "rb") as fc:
                sig, lues = pickle.load(fc)
            if sig != signature:
                lues = {}
        if not lues:
            items_copie: dict[str, list[GridItem]] = {}
            for cid, iid in par_cle:
                if iid in par_id:
                    items_copie.setdefault(cid, []).append(par_id[iid])
            taches = []
            for cid, its in items_copie.items():
                its.sort(key=lambda it: pos[it.item_id])
                for j, t in enumerate(trans.get(cid, [])[:3]):
                    if t:
                        taches.append((cid, j, t, its))
            with Pool(processes=min(16, os.cpu_count() or 1)) as pool:
                for cle, ecrits in pool.imap_unordered(_aligner, taches, chunksize=20):
                    lues[cle] = ecrits
            with open(cache, "wb") as fc:
                pickle.dump((signature, lues), fc)

    rows = []
    for (cid, iid), r in par_cle.items():
        if r.get("exclusion") is not None or r.get("blank"):
            continue
        y = "" if r.get("y_true") is None else str(r["y_true"]).strip()
        if iid not in pos or not (y in CODES or (sans_expert and y == "")):
            continue
        cl = r.get("codes_lecteurs") or [None, None, None]
        cl = [c if c in CODES else "NA" for c in cl]
        row = dict(
            copy=cid,
            item=iid,
            pos=pos[iid],
            type=par_id[iid].type,
            y=y,
            vote=str(r["y_pred"]),
            conf=r.get("confidence") or 0.0,
            **{f"c_{lec}": c for lec, c in zip(LECTEURS, cl, strict=True)},
        )
        if formes:
            for j, lec in enumerate(LECTEURS):
                ecrits = lues.get((cid, j))
                lu = None if ecrits is None or cl[j] == "NA" else ecrits.get(iid, "")
                row[f"f_{lec}"] = lu
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["copy", "pos"]).reset_index(drop=True)


def ajouter_variables(df: pd.DataFrame, formes: bool) -> pd.DataFrame:
    """Variables de la copie, des voisins et des formes (sans le code expert)."""
    c = df[[f"c_{lec}" for lec in LECTEURS]]
    df["unanime"] = (c.nunique(axis=1) == 1).astype(int)
    df["n9"] = (c == "9").sum(axis=1)
    df["n0"] = (c == "0").sum(axis=1)
    g = df.groupby("copy")
    df["copie_non_unan"] = 1 - g["unanime"].transform("mean")
    for lec in LECTEURS:
        df[f"copie_9_{lec}"] = g[f"c_{lec}"].transform(lambda s: (s == "9").mean())
        df[f"copie_0_{lec}"] = g[f"c_{lec}"].transform(lambda s: (s == "0").mean())
    for d, nom in ((1, "prec"), (-1, "suiv")):
        ok = (df["copy"].shift(d) == df["copy"]) & (df["pos"].shift(d) == df["pos"] - d)
        for k in ("n9", "n0"):
            df[f"{k}_{nom}"] = np.where(ok, df[k].shift(d), -1)
    if formes:
        for lec in LECTEURS:
            df[f"d_{lec}"] = [
                distance(lu, a) for lu, a in zip(df[f"f_{lec}"], df["attendu"], strict=True)
            ]
        f = df[[f"f_{lec}" for lec in LECTEURS]].fillna("<na>")
        df["accord_formes"] = f.apply(lambda r: max(Counter(r).values()), axis=1)
    return df


VARS_COPIE = ["copie_non_unan"] + [f"copie_{k}_{lec}" for k in "90" for lec in LECTEURS]
VARS_VOISINS = [f"{k}_{n}" for k in ("n9", "n0") for n in ("prec", "suiv")]


def matrice(df: pd.DataFrame, contexte: bool, formes: bool) -> np.ndarray:
    """Variables communes à tous les items (codes, contexte, classes de lecture)."""
    cols = [(df[f"c_{lec}"] == v).to_numpy(float) for lec in LECTEURS for v in CODES]
    if contexte:
        v = df[VARS_VOISINS].to_numpy(float)
        cols += list(df[VARS_COPIE].to_numpy(float).T) + list((v > 0).T) + list((v < 0).T)
    if formes:
        for lec in LECTEURS:
            cols += [(df[f"cl_{lec}"] == k).to_numpy(float) for k in CLASSES]
            cols.append(df[f"d_{lec}"].to_numpy(float))
        cols.append(df["accord_formes"].to_numpy(float))
    return np.column_stack(cols).astype(float)


def formes_frequentes(tr: pd.DataFrame) -> dict[str, list[str]]:
    """Par item, les formes lues les plus fréquentes autres que l'attendue (apprentissage)."""
    out: dict[str, list[str]] = {}
    for item, d in tr.groupby("item"):
        att = d["attendu"].iloc[0]
        cnt: Counter = Counter()
        for lec in LECTEURS:
            cnt.update(x for x in d[f"f_{lec}"] if x is not None and x != att)
        out[item] = [f for f, n in cnt.most_common(N_FORMES_FREQ) if n >= MIN_FORMES_FREQ]
    return out


def matrice_formes_item(d: pd.DataFrame, liste: list[str]) -> np.ndarray:
    """Pour un item : nombre de lecteurs ayant lu chacune de ses formes fréquentes."""
    if not liste:
        return np.zeros((len(d), 0))
    f = d[[f"f_{lec}" for lec in LECTEURS]].to_numpy(object)
    return np.column_stack([(f == x).sum(1) for x in liste]).astype(float)


# ─── Modèles ─────────────────────────────────────────────────────────────────
def proba_pleine(clf, X: np.ndarray) -> np.ndarray:
    """Probabilités sur les 3 codes, même si une classe manque à l'apprentissage."""
    p_full = np.zeros((len(X), 3))
    p = clf.predict_proba(X)
    for j, cl in enumerate(clf.classes_):
        p_full[:, CODES.index(cl)] = p[:, j]
    return p_full


#: Chaque modèle se sépare en deux temps : `ajuster(tr)` renvoie un objet picklable
#: (ce qui est enregistré par `--sauver`), `predire(modele, te)` les probabilités
#: (1, 9, 0). Les variables de `te` ne dépendent jamais du code expert.


def ajuster_table(tr: pd.DataFrame, alpha: float = 2.0) -> dict:
    """Par item : fréquence du code expert pour chaque combinaison des trois codes,
    lissée vers la même combinaison tous items du même type confondus."""
    cle = [f"c_{lec}" for lec in LECTEURS]
    y1 = pd.get_dummies(tr["y"]).reindex(columns=CODES, fill_value=0).astype(float)
    t = pd.concat([tr[["item", "type", *cle]], y1], axis=1)
    prior_item = t.groupby("item")[CODES].sum()
    return {
        "alpha": alpha,
        "glob": t.groupby(["type", *cle])[CODES].sum(),
        "loc": t.groupby(["item", *cle])[CODES].sum(),
        "prior_item": prior_item.div(prior_item.sum(axis=1), axis=0),
    }


def predire_table(m: dict, te: pd.DataFrame) -> np.ndarray:
    """Probabilités (1, 9, 0) lues dans les tables lissées de `ajuster_table`."""
    alpha, glob, loc, prior_item = m["alpha"], m["glob"], m["loc"], m["prior_item"]
    cle = [f"c_{lec}" for lec in LECTEURS]
    out = np.zeros((len(te), 3))
    for i, r in enumerate(te[["item", "type", *cle]].itertuples(index=False)):
        prior = prior_item.loc[r.item].to_numpy() if r.item in prior_item.index else np.ones(3) / 3
        kg = (r.type, *r[2:])
        if kg in glob.index:
            n = glob.loc[kg].to_numpy()
            prior = (n + alpha * prior) / (n.sum() + alpha)
        kl = (r.item, *r[2:])
        n = loc.loc[kl].to_numpy() if kl in loc.index else np.zeros(3)
        out[i] = (n + alpha * prior) / (n.sum() + alpha)
    return out


def ajuster_logit_item(tr: pd.DataFrame, contexte: bool, formes: bool, c_reg: float = 1.0) -> dict:
    """Une régression logistique multinomiale par item (régularisation L2).

    Par item : soit le code constant vu à l'apprentissage (une seule classe), soit
    le classifieur, la standardisation (moyenne, écart type) et la liste des formes
    fréquentes de l'item.
    """
    x_tr = matrice(tr, contexte, formes)
    freq = formes_frequentes(tr) if formes else {}
    ytr_all = tr["y"].to_numpy()
    par_item: dict = {}
    for item, idx_tr in tr.groupby("item").indices.items():
        ytr = ytr_all[idx_tr]
        if len(set(ytr)) < 2:
            par_item[item] = {"constante": ytr[0]}
            continue
        liste = freq.get(item, []) if formes else []
        a = x_tr[idx_tr]
        if formes:
            a = np.column_stack([a, matrice_formes_item(tr.iloc[idx_tr], liste)])
        mu, sd = a.mean(0), a.std(0) + 1e-9
        clf = LogisticRegression(C=c_reg, max_iter=3000)
        clf.fit((a - mu) / sd, ytr)
        par_item[item] = {"clf": clf, "mu": mu, "sd": sd, "formes_freq": liste}
    return {"contexte": contexte, "formes": formes, "par_item": par_item}


def predire_logit_item(m: dict, te: pd.DataFrame) -> np.ndarray:
    """Item absent de l'apprentissage : code 1 avec probabilité 1 (comme avant)."""
    out = np.zeros((len(te), 3))
    x_te = matrice(te, m["contexte"], m["formes"])
    for item, idx_te in te.groupby("item").indices.items():
        mi = m["par_item"].get(item)
        if mi is None or "constante" in mi:
            out[idx_te, CODES.index(mi["constante"]) if mi else 0] = 1.0
            continue
        b = x_te[idx_te]
        if m["formes"]:
            b = np.column_stack([b, matrice_formes_item(te.iloc[idx_te], mi["formes_freq"])])
        out[idx_te] = proba_pleine(mi["clf"], (b - mi["mu"]) / mi["sd"])
    return out


def _x_boosting(d: pd.DataFrame, formes: bool) -> np.ndarray:
    return np.column_stack([d["pos"].to_numpy(float), matrice(d, True, formes)])


def ajuster_boosting(tr: pd.DataFrame, formes: bool) -> dict:
    """Un seul modèle commun (gradient boosting), l'item en variable catégorielle."""
    clf = HistGradientBoostingClassifier(
        categorical_features=[0],
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=0,
    )
    clf.fit(_x_boosting(tr, formes), tr["y"].to_numpy())
    return {"formes": formes, "clf": clf}


def predire_boosting(m: dict, te: pd.DataFrame) -> np.ndarray:
    """Probabilités (1, 9, 0) du gradient boosting enregistré."""
    return proba_pleine(m["clf"], _x_boosting(te, m["formes"]))


def m_table(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    """Apprend la table sur `tr` et prédit `te`."""
    return predire_table(ajuster_table(tr), te)


def m_logit_item(tr: pd.DataFrame, te: pd.DataFrame, contexte: bool, formes: bool) -> np.ndarray:
    """Apprend les logits par item sur `tr` et prédit `te`."""
    return predire_logit_item(ajuster_logit_item(tr, contexte, formes), te)


def m_boosting(tr: pd.DataFrame, te: pd.DataFrame, formes: bool) -> np.ndarray:
    """Apprend le boosting sur `tr` et prédit `te`."""
    return predire_boosting(ajuster_boosting(tr, formes), te)


#: Identifiant de chaque modèle dans le nom de run exporté (segment « prompt » de la
#: convention du site : minuscules, chiffres et tirets, sans tiret bas).
SLUGS = {
    "table (3 codes × item)": "table",
    "logit/item, + copie + voisins": "logit-contexte",
    "boosting, + copie + voisins": "boosting-contexte",
    "logit/item, + formes lues": "logit-formes",
    "boosting, + formes lues": "boosting-formes",
}

#: Seuls champs du JSONL du vote repris à l'export : ceux que lit le site, plus le
#: code du vote et les probabilités. Le site garde tous ses runs en mémoire : avec
#: les transcriptions (≈ 330 Mo par fichier), le runner GitHub manque de mémoire.
CHAMPS_GARDES = (
    "copy_id",
    "item_id",
    "y_true",
    "y_pred",
    "confidence",
    "exclusion",
    "blank",
    "ink_ratio",
    "model",
    "model_stage2",
    "approach",
    "transcription",
    "codes_lecteurs",
)


def ajusteurs(formes: bool) -> dict:
    """Nom → (ajuster(tr), predire(modele, te))."""
    m = {
        "table (3 codes × item)": (ajuster_table, predire_table),
        "logit/item, + copie + voisins": (
            lambda tr: ajuster_logit_item(tr, True, False),
            predire_logit_item,
        ),
        "boosting, + copie + voisins": (lambda tr: ajuster_boosting(tr, False), predire_boosting),
    }
    if formes:
        m["logit/item, + formes lues"] = (
            lambda tr: ajuster_logit_item(tr, True, True),
            predire_logit_item,
        )
        m["boosting, + formes lues"] = (lambda tr: ajuster_boosting(tr, True), predire_boosting)
    return m


#: Fonction de prédiction de chaque modèle enregistré (les lambdas ne se picklent pas).
PREDIRE = {
    "table (3 codes × item)": predire_table,
    "logit/item, + copie + voisins": predire_logit_item,
    "boosting, + copie + voisins": predire_boosting,
    "logit/item, + formes lues": predire_logit_item,
    "boosting, + formes lues": predire_boosting,
}


def modeles(formes: bool) -> dict:
    return {k: (lambda tr, te, a=a, p=p: p(a(tr), te)) for k, (a, p) in ajusteurs(formes).items()}


# ─── Décision et indicateurs ─────────────────────────────────────────────────
def decision(p: np.ndarray, sans_biais: bool) -> np.ndarray:
    """Code retenu. `sans_biais` : on pondère P(9) pour que la part de 9 prédits égale
    la part attendue Σ P(9) / n (estimée sans code expert si P est calibrée)."""
    if not sans_biais:
        return np.array(CODES)[p.argmax(1)]
    cible = p[:, 1].mean()
    lo, hi = -4.0, 4.0
    for _ in range(40):
        w = (lo + hi) / 2
        q = p.copy()
        q[:, 1] *= np.exp(w)
        part = (q.argmax(1) == 1).mean()
        lo, hi = (w, hi) if part < cible else (lo, w)
    q = p.copy()
    q[:, 1] *= np.exp((lo + hi) / 2)
    return np.array(CODES)[q.argmax(1)]


def decision_9_0(p: np.ndarray, mot: np.ndarray, n_tours: int = 4) -> np.ndarray:
    """Décision sans biais étendue au code 0.

    Trois poids : un pour P(9), un pour P(0) sur les mots, un pour P(0) sur la
    ponctuation. Chacun est ajusté (bissection, tours alternés) pour que la part de
    codes prédits égale la part attendue Σ P / n, sur tous les items pour le 9, sur
    chaque type d'item pour le 0. Aucun code expert n'est utilisé.
    """
    lw = np.zeros((len(p), 3))  # log-poids par item et par code

    def pred() -> np.ndarray:
        return (p * np.exp(lw)).argmax(1)

    def ajuster(code: int, masque: np.ndarray) -> None:
        cible = p[masque, code].mean()
        lo, hi = -6.0, 6.0
        for _ in range(40):
            w = (lo + hi) / 2
            lw[masque, code] = w
            part = (pred()[masque] == code).mean()
            lo, hi = (w, hi) if part < cible else (lo, w)
        lw[masque, code] = (lo + hi) / 2

    tous = np.ones(len(p), dtype=bool)
    for _ in range(n_tours):
        ajuster(1, tous)
        ajuster(2, mot)
        ajuster(2, ~mot)
    return np.array(CODES)[pred()]


def indicateurs(df: pd.DataFrame, pred: np.ndarray) -> dict:
    y = df["y"].to_numpy()
    mot = (df["type"] == "mot").to_numpy()
    return {
        "accord": (pred == y).mean(),
        "kappa": cohen_kappa_score(y, pred),
        "kappa_mots": cohen_kappa_score(y[mot], pred[mot]),
        "kappa_ponct": cohen_kappa_score(y[~mot], pred[~mot]),
        "biais_pt": ((pred == "9").mean() - (y == "9").mean()) * 100,
        "fautes_ratees": (pred[mot & (y == "9")] == "1").mean(),
        "fautes_inventees": (pred[mot & (y == "1")] == "9").mean(),
        "ponct_non_vue": (pred[~mot & (y == "1")] == "0").mean(),
    }


def residuelle(df: pd.DataFrame, pred: np.ndarray, incertitude: np.ndarray, taux: float) -> float:
    """Erreur résiduelle si l'humain corrige la part `taux` des items les plus incertains."""
    y = df["y"].to_numpy()
    n = int(round(taux * len(y)))
    faux = pred != y
    faux[np.argsort(-incertitude, kind="stable")[:n]] = False
    return faux.mean()


def ece(df: pd.DataFrame, p: np.ndarray, nbins: int = 10) -> float:
    y = df["y"].to_numpy()
    conf = p.max(1)
    juste = np.array(CODES)[p.argmax(1)] == y
    bins = np.minimum((conf * nbins).astype(int), nbins - 1)
    return sum(
        (bins == b).mean() * abs(juste[bins == b].mean() - conf[bins == b].mean())
        for b in range(nbins)
        if (bins == b).any()
    )


def preparer(path: str, grid_path: str, formes: bool, sans_expert: bool = False) -> pd.DataFrame:
    df = charger(path, grid_path, formes, sans_expert)
    grid = load_grid(grid_path)
    att = {it.item_id: it.attendu for it in grid.items}
    df["attendu"] = df["item"].map(att)
    if formes:
        par_id = {it.item_id: it for it in grid.items}
        for lec in LECTEURS:
            df[f"cl_{lec}"] = [
                classe_lecture(lu, par_id[i])
                for lu, i in zip(df[f"f_{lec}"], df["item"], strict=True)
            ]
    return ajouter_variables(df, formes)


# ─── Mode 1 : validation croisée sur un corpus ───────────────────────────────
ITEMS_DIAG = [17, 22, 33, 34, 35, 59, 67, 73, 74]


def exporter(
    df: pd.DataFrame,
    oof: dict[str, np.ndarray],
    source: str,
    dossier: str,
    annee: int,
    suffixe: str = "",
) -> None:
    """Écrit un JSONL par modèle et par décision, au format et au nom lus par le site.

    Chaque fichier reprend le JSONL du vote ligne à ligne ; sur les items évaluables,
    `y_pred` devient la décision du modèle (prédiction hors pli, ou d'un modèle
    enregistré) et `confidence` la probabilité du code retenu. Les items écartés gardent
    le code du vote : ils sortent des métriques de toute façon.

    Args:
        df: items évaluables (sortie de `preparer`), dans l'ordre des lignes de `oof`.
        oof: probabilités (1, 9, 0) par modèle.
        source: JSONL du vote dont les fichiers sont dérivés.
        dossier: dossier de sortie.
        annee: année de la dictée, pour le nom de run.
        suffixe: ajouté au segment du modèle (ex. « -appris2015 »).
    """
    nom_src = Path(source).name.removesuffix("_predictions.jsonl")
    prefixe = f"dictee{annee}_two_stage_vote_"
    if annee == 2015 and nom_src.startswith("dictee_two_stage_vote_"):
        prefixe = "dictee_two_stage_vote_"  # ancien nom du run 2015, sans l'année
    if not nom_src.startswith(prefixe):
        raise SystemExit(f"Nom de run du vote inattendu : {nom_src} (attendu : {prefixe}…)")
    modeles_run = nom_src[len(prefixe) :]
    cles = list(zip(df["copy"], df["item"], strict=True))
    Path(dossier).mkdir(parents=True, exist_ok=True)
    for k, p in oof.items():
        for sb in (False, True):
            pred = decision(p, sb)
            conf = p[np.arange(len(p)), [CODES.index(c) for c in pred]]
            par_cle = {
                c: (y, float(v), [round(float(x), 4) for x in pr])
                for c, y, v, pr in zip(cles, pred, conf, p, strict=True)
            }
            slug = "vote-" + SLUGS[k] + suffixe + ("-sansbiais" if sb else "")
            nom = f"dictee{annee}_two_stage_{slug}_{modeles_run}_predictions.jsonl"
            sortie = Path(dossier) / nom
            with open(source, encoding="utf-8") as fi, open(sortie, "w", encoding="utf-8") as fo:
                for line in fi:
                    if not line.strip():
                        continue
                    complet = json.loads(line)
                    r = {c: complet[c] for c in CHAMPS_GARDES if c in complet}
                    r["y_pred_vote"] = r.get("y_pred")
                    trouve = par_cle.get((r["copy_id"], r["item_id"]))
                    if trouve is not None:
                        r["y_pred"], r["confidence"], r["proba_1_9_0"] = trouve
                    r["agregation"] = slug
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  exporté : {sortie.name}", flush=True)


def validation_croisee(df: pd.DataFrame, formes: bool, n_folds: int) -> dict[str, np.ndarray]:
    mods = modeles(formes)
    oof = {k: np.zeros((len(df), 3)) for k in mods}
    for f, (itr, ite) in enumerate(GroupKFold(n_splits=n_folds).split(df, groups=df["copy"])):
        tr, te = df.iloc[itr].reset_index(drop=True), df.iloc[ite].reset_index(drop=True)
        for k, fn in mods.items():
            oof[k][ite] = fn(tr, te)
        print(f"  pli {f + 1}/{n_folds} fait", flush=True)

    vote = df["vote"].to_numpy()
    taux_vote = 1 - df["unanime"].mean()
    lignes = [{"approche": "vote majoritaire", **indicateurs(df, vote)}]
    renvois = [
        {
            "approche": "vote majoritaire",
            f"{taux_vote:.1%}": residuelle(df, vote, 1 - df["conf"].to_numpy(), taux_vote),
        }
    ]
    for k, p in oof.items():
        for sb in (False, True):
            pred = decision(p, sb)
            nom = k + (" [sans biais]" if sb else "")
            lignes.append({"approche": nom, **indicateurs(df, pred), "ECE": ece(df, p)})
            if not sb:
                rv = {"approche": k}
                for t in (0.05, 0.10, 0.15, taux_vote, 0.25):
                    rv[f"{t:.1%}"] = residuelle(df, pred, 1 - p.max(1), t)
                renvois.append(rv)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n== Indicateurs (validation croisée par copie, prédictions hors pli) ==")
    print(pd.DataFrame(lignes).set_index("approche").round(4).to_string())
    print("\n== Erreur résiduelle selon le taux de renvoi ==")
    print(pd.DataFrame(renvois).set_index("approche").round(4).to_string())
    cible = renvois[0][f"{taux_vote:.1%}"]
    print(f"\nRenvoi nécessaire pour l'erreur résiduelle du vote ({cible:.2%}) :")
    for k, p in oof.items():
        pred = decision(p, False)
        t = next(
            (
                t
                for t in np.arange(0, 0.4, 0.0025)
                if residuelle(df, pred, 1 - p.max(1), t) <= cible
            ),
            None,
        )
        print(f"  {k:40s} {t:.2%}" if t is not None else f"  {k:40s} > 40 %")

    print("\n== Taux de faute (part des items codés 9) ==")
    print(f"  expert {(df['y'] == '9').mean():.2%} | vote {(vote == '9').mean():.2%}")
    for k, p in oof.items():
        print(
            f"  {k:40s} Σ P(9)/n {p[:, 1].mean():.2%} | argmax {(decision(p, False) == '9').mean():.2%}"
        )

    print("\n== Accord sur les items du diagnostic ==")
    d = df.assign(vote_ok=vote == df["y"])
    for k, p in oof.items():
        d[k] = decision(p, False) == df["y"]
    tab = d.groupby(["pos", "attendu"])[["vote_ok", *oof]].mean().reset_index()
    tab["pos"] += 1
    tab = tab[tab["pos"].isin(ITEMS_DIAG)]
    print(tab.round(3).to_string(index=False))
    return oof


# ─── Mode 2 : transposition vers un autre corpus ─────────────────────────────
def transposition(
    src: pd.DataFrame, cib: pd.DataFrame, formes: bool, n_train: list[int], n_rep: int
) -> None:
    commun = set(src["copy"]) & set(cib["copy"])
    if commun:
        print(f"  {len(commun)} copies présentes dans les deux corpus : retirées de la source")
        src = src[~src["copy"].isin(commun)].reset_index(drop=True)
    print(f"source : {src['copy'].nunique()} copies, cible : {cib['copy'].nunique()} copies")
    nom_m = "logit/item, + formes lues" if formes else "logit/item, + copie + voisins"
    fn = modeles(formes)[nom_m]
    # Taux de faute source : expert et estimation hors pli (même modèle).
    oof = np.zeros((len(src), 3))
    for itr, ite in GroupKFold(n_splits=5).split(src, groups=src["copy"]):
        oof[ite] = fn(src.iloc[itr].reset_index(drop=True), src.iloc[ite].reset_index(drop=True))
    t_src = {
        "expert": (src["y"] == "9").mean(),
        "vote": (src["vote"] == "9").mean(),
        "modèle": oof[:, 1].mean(),
    }

    rng = np.random.default_rng(0)
    copies = cib["copy"].unique()
    res = []
    for n in n_train:
        for rep in range(n_rep):
            sel = set(rng.choice(copies, size=n, replace=False))
            tr_c = cib[cib["copy"].isin(sel)].reset_index(drop=True)
            te = cib[~cib["copy"].isin(sel)].reset_index(drop=True)
            vote = te["vote"].to_numpy()
            taux_vote = 1 - te["unanime"].mean()
            r_vote = residuelle(te, vote, 1 - te["conf"].to_numpy(), taux_vote)
            ligne = {
                "n": n,
                "rep": rep,
                "vote_kappa": cohen_kappa_score(te["y"], vote),
                "vote_biais": indicateurs(te, vote)["biais_pt"],
                "vote_resid": r_vote,
                "t_expert": (te["y"] == "9").mean(),
                "t_vote": (vote == "9").mean(),
            }
            for nom, tr in (
                ("source", src),
                ("cible", tr_c),
                ("source+cible", pd.concat([src, tr_c], ignore_index=True)),
            ):
                p = fn(tr, te)
                pred = decision(p, False)
                ligne[f"{nom}_kappa"] = cohen_kappa_score(te["y"], pred)
                ligne[f"{nom}_biais"] = indicateurs(te, decision(p, True))["biais_pt"]
                ligne[f"{nom}_resid"] = residuelle(te, pred, 1 - p.max(1), taux_vote)
                ligne[f"{nom}_t"] = p[:, 1].mean()
            res.append(ligne)
            print(f"  n={n} rép. {rep + 1}/{n_rep} faite", flush=True)
    r = pd.DataFrame(res)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(
        f"\n== Transposition ({nom_m}), cible hors copies d'apprentissage, moyenne des répétitions =="
    )
    cols = [c for c in r.columns if c.endswith(("kappa", "biais", "resid"))]
    print(r.groupby("n")[cols].mean().round(4).T.to_string())
    print("\n== Taux de faute : source → cible (copies de test) ==")
    m = r.groupby("n").mean(numeric_only=True)
    for n, row in m.iterrows():
        d_exp = row["t_expert"] - t_src["expert"]
        print(
            f"  n={n}: expert {t_src['expert']:.2%} → {row['t_expert']:.2%} (Δ {d_exp * 100:+.2f} pt)"
        )
        print(
            f"        vote   {t_src['vote']:.2%} → {row['t_vote']:.2%} "
            f"(Δ {(row['t_vote'] - t_src['vote']) * 100:+.2f} pt)"
        )
        for nom in ("source", "cible", "source+cible"):
            if f"{nom}_t" in row and not np.isnan(row[f"{nom}_t"]):
                print(
                    f"        modèle {nom:13s} {t_src['modèle']:.2%} → {row[f'{nom}_t']:.2%} "
                    f"(Δ {(row[f'{nom}_t'] - t_src['modèle']) * 100:+.2f} pt)"
                )


# ─── Mode 3 : enregistrer un modèle, l'appliquer à un autre corpus ───────────
VERSION_MODELE = 1


def sauver(df: pd.DataFrame, formes: bool, chemin: str, source: str, grid_path: str) -> None:
    """Apprend tous les modèles sur l'ensemble du corpus et les enregistre (pickle).

    Le fichier contient les formes lues les plus fréquentes par item (des écritures
    d'élèves) et les identifiants de copies : il reste dans `data/`, jamais versionné.
    """
    mods = {}
    for k, (ajuster, _) in ajusteurs(formes).items():
        mods[k] = ajuster(df)
        print(f"  appris : {k}", flush=True)
    paquet = {
        "version": VERSION_MODELE,
        "formes": formes,
        "grid": grid_path,
        "source": Path(source).name,
        "copies": sorted(df["copy"].unique()),
        "n_items": len(df),
        "taux_9_expert": float((df["y"] == "9").mean()),
        "sklearn": sklearn.__version__,
        "modeles": mods,
    }
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "wb") as f:
        pickle.dump(paquet, f)
    print(f"Modèles enregistrés : {chemin} ({len(mods)} modèles, {df['copy'].nunique()} copies)")


def charger_paquet(chemin: str) -> dict:
    """Relit un fichier de `--sauver` et vérifie ses versions."""
    with open(chemin, "rb") as f:
        paquet = pickle.load(f)
    if paquet.get("version") != VERSION_MODELE:
        raise SystemExit(f"Version de modèle {paquet.get('version')} ≠ {VERSION_MODELE}")
    if paquet["sklearn"] != sklearn.__version__:
        print(
            f"Attention : modèle appris avec scikit-learn {paquet['sklearn']}, "
            f"version courante {sklearn.__version__}"
        )
    return paquet


def appliquer(paquet: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Probabilités de chaque modèle enregistré ; indicateurs si le code expert existe."""
    probas = {k: PREDIRE[k](m, df) for k, m in paquet["modeles"].items()}
    print(f"Modèles appris sur {paquet['source']} ({len(paquet['copies'])} copies)")

    corrige = df["y"].isin(CODES).to_numpy()
    commun = df["copy"].isin(set(paquet["copies"])).to_numpy()
    if commun.any():
        print(
            f"  {df.loc[commun, 'copy'].nunique()} copies vues à l'apprentissage : "
            "écartées des indicateurs"
        )
    ev = corrige & ~commun
    print(f"Items avec code expert (hors copies d'apprentissage) : {ev.sum()} / {len(df)}")

    print("\n== Taux de faute (part des items codés 9), tous items ==")
    print(f"  vote {(df['vote'] == '9').mean():.2%}")
    for k, p in probas.items():
        print(
            f"  {k:40s} Σ P(9)/n {p[:, 1].mean():.2%} | argmax "
            f"{(decision(p, False) == '9').mean():.2%}"
        )
    if not ev.any():
        return probas

    d = df[ev].reset_index(drop=True)
    vote = d["vote"].to_numpy()
    taux_vote = 1 - d["unanime"].mean()
    lignes = [
        {
            "approche": "vote majoritaire",
            **indicateurs(d, vote),
            "resid": residuelle(d, vote, 1 - d["conf"].to_numpy(), taux_vote),
        }
    ]
    for k, p_all in probas.items():
        p = p_all[ev]
        for sb in (False, True):
            pred = decision(p, sb)
            lignes.append(
                {
                    "approche": k + (" [sans biais]" if sb else ""),
                    **indicateurs(d, pred),
                    "ECE": ece(d, p),
                    "resid": residuelle(d, pred, 1 - p.max(1), taux_vote),
                }
            )
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(
        f"\n== Indicateurs sur la cible (resid : erreur résiduelle à {taux_vote:.1%} de renvoi) =="
    )
    print(pd.DataFrame(lignes).set_index("approche").round(4).to_string())
    t_src = paquet["taux_9_expert"]
    t_cib = (d["y"] == "9").mean()
    print(
        f"\nTaux de faute expert : source {t_src:.2%} → cible {t_cib:.2%} "
        f"(Δ {(t_cib - t_src) * 100:+.2f} pt)"
    )
    return probas


# ─── Main ────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="JSONL du vote (corpus source)")
    ap.add_argument("--cible", help="JSONL du vote sur un autre corpus : mode transposition")
    ap.add_argument("--grid", default="configs/grille_dictee_2015.json")
    ap.add_argument("--formes", action="store_true", help="ajouter les variables de forme lue")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-train", default="100,200", help="copies cible pour apprendre")
    ap.add_argument("--repetitions", type=int, default=5)
    ap.add_argument(
        "--export",
        metavar="DOSSIER",
        help="validation croisée : écrire un JSONL par modèle et par décision (format du site)",
    )
    ap.add_argument(
        "--annee",
        type=int,
        help="année du corpus, pour --export "
        "(défaut : lue dans le nom « dictee<année>_ », sinon 2015)",
    )
    ap.add_argument(
        "--sauver",
        metavar="PKL",
        help="apprendre sur tout --predictions et enregistrer les modèles",
    )
    ap.add_argument(
        "--appliquer",
        metavar="PKL",
        help="appliquer des modèles enregistrés à --predictions (corrigé ou non)",
    )
    args = ap.parse_args()
    if sum(map(bool, (args.cible, args.sauver, args.appliquer))) > 1:
        ap.error("--cible, --sauver et --appliquer s'excluent.")
    if args.export and (args.cible or args.sauver):
        ap.error("--export s'applique à la validation croisée ou à --appliquer.")
    if args.annee is None:
        m = re.match(r"dictee(\d{4})_", Path(args.predictions).name)
        args.annee = int(m.group(1)) if m else 2015

    if args.appliquer:
        paquet = charger_paquet(args.appliquer)
        df = preparer(args.predictions, paquet["grid"], paquet["formes"], sans_expert=True)
        print(f"{df['copy'].nunique()} copies, {len(df)} items évaluables (cible)")
        probas = appliquer(paquet, df)
        if args.export:
            annee_src = re.search(r"dictee(\d{4})_", paquet["source"])
            suffixe = f"-appris{annee_src.group(1) if annee_src else 2015}"
            exporter(df, probas, args.predictions, args.export, args.annee, suffixe)
        return

    src = preparer(args.predictions, args.grid, args.formes)
    print(f"{src['copy'].nunique()} copies, {len(src)} items évaluables (source)")
    print("Répartition expert :", dict(Counter(src["y"])))
    if args.formes:
        for lec in LECTEURS:
            print(f"  classes lues {lec} :", dict(Counter(src[f"cl_{lec}"]).most_common()))
    if args.sauver:
        sauver(src, args.formes, args.sauver, args.predictions, args.grid)
    elif args.cible:
        cib = preparer(args.cible, args.grid, args.formes)
        transposition(
            src, cib, args.formes, [int(x) for x in args.n_train.split(",")], args.repetitions
        )
    else:
        oof = validation_croisee(src, args.formes, args.folds)
        if args.export:
            exporter(src, oof, args.predictions, args.export, args.annee)


if __name__ == "__main__":
    main()
