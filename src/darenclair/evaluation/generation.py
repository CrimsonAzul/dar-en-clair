"""Evalue la generation sur eval/questions.jsonl a partir des contextes deja calcules par
python -m darenclair.evaluation.recherche (pas de GPU ni de base ici : le LLM a la carte seul).

Mesures :
- pieges : part refusee (par le seuil du reranker ou par le LLM, qui repond HORS_CORPUS) ;
- questions normales : part repondue, precision et rappel des citations au niveau article,
  citations inventees ([S9] alors qu'il n'y a que 5 passages), reponses sans aucune citation ;
- calculs : le montant attendu (calcule a la main) apparait-il dans la reponse ?
Pas de juge LLM pour la fidelite : il faudrait d'abord le valider sur 20 reponses notees a la main.

Usage : python -m darenclair.evaluation.generation --split dev
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from darenclair.evaluation.jeux import RACINE, RESULTATS, SPLITS, charger_questions
from darenclair.evaluation.metrics import bootstrap_ic, citation_precision, citation_rappel
from darenclair.generation.calcul import montant_present
from darenclair.generation.llm import choisir_llm
from darenclair.generation.repondre import generer, refus_seuil
from darenclair.ingest.corpus import charger_chunks


def calcul_correct(resultat: dict) -> bool:
    """Le montant attendu doit sortir d'un outil ET figurer dans la reponse. Le texte seul ne
    suffit pas : un modele peut ecrire le bon nombre par hasard (le loyer annuel, par exemple)."""
    attendu = resultat["calcul_attendu"]
    rep = resultat["reponse"]
    par_outil = any(
        abs(c["resultat"].get("resultat", {}).get("montant", -1) - attendu) < 0.5
        for c in rep["appels_outils"]
    )
    return par_outil and montant_present(rep["texte"], attendu)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--questions", type=Path, help="par defaut le fichier du split (evaluation/jeux.py)")
    ap.add_argument("--n", type=int, default=5, help="passages donnes au LLM")
    a = ap.parse_args()

    recherche = json.loads((RESULTATS / f"recherche_{a.split}.json").read_text(encoding="utf-8"))
    seuil = recherche["seuil_refus"]
    contextes = {d["id"]: d for d in recherche["questions"]}
    questions = charger_questions(a.split, a.questions)
    chunks = {c.id: c for c in charger_chunks()}
    llm = choisir_llm()
    print(f"{len(questions)} questions ({a.split}), LLM {llm.nom}, seuil de refus {seuil:.4f}")

    resultats, erreurs = [], []
    debut = time.time()
    for q in questions:
        ctx = contextes[q["id"]]
        comprise = ctx.get("question_comprise")  # darija : version francaise utilisee par la recherche
        if ctx["score_max"] < seuil:
            rep = refus_seuil(q["question"], comprise)
        else:
            ids = ctx["candidats"][: a.n]
            rep = None
            for essai in (1, 2):  # un appel bloque (GPU partage, modele qui s'emballe) : on reessaie une fois
                try:
                    rep = generer(q["question"], [chunks[i] for i in ids], ctx["scores_reranker"][: a.n],
                                  llm, comprise)
                    break
                except OSError as e:  # delai depasse ou serveur injoignable
                    print(f"  {q['id']} essai {essai} en echec : {type(e).__name__}", flush=True)
            if rep is None:
                erreurs.append(q["id"])  # exclue des mesures, signalee dans le resume
                continue
        cites = {p["article_id"] for p in rep.passages if p["cite"]}
        resultats.append({
            "id": q["id"], "type": q["type"], "langue": q["langue"], "variete": q.get("variete"),
            "question": q["question"],
            "attendu": q["reponse_attendue"], "sources": q["sources"], "calcul_attendu": q.get("calcul_attendu"),
            "reponse": asdict(rep), "articles_cites": sorted(cites),
        })
        print(f"  {q['id']} {'REFUS (' + rep.motif_refus + ')' if rep.refus else 'repondu'}", flush=True)
    duree = time.time() - debut

    pieges = [r for r in resultats if not r["sources"]]
    normaux = [r for r in resultats if r["sources"]]
    repondus = [r for r in normaux if not r["reponse"]["refus"]]
    print(f"\n== {llm.nom}, {a.split} ({duree / max(len(questions), 1):.1f} s par question)")
    if erreurs:
        print(f"  ATTENTION : {len(erreurs)} question(s) sans reponse du LLM, exclues des mesures : {erreurs}")
    print(f"  pieges refuses              : {sum(r['reponse']['refus'] for r in pieges)}/{len(pieges)}"
          f"  (dont par le LLM : {sum(r['reponse']['motif_refus'] == 'llm' for r in pieges)})")
    print(f"  questions normales repondues : {len(repondus)}/{len(normaux)}"
          f"  (refus par le LLM : {sum(r['reponse']['motif_refus'] == 'llm' for r in normaux)})")
    utiles = [r for r in repondus if set(r["articles_cites"]) & set(r["sources"])]
    print(f"  reponses utiles              : {len(utiles)}/{len(normaux)}  (au moins un article attendu cite)")
    if any(r["variete"] for r in normaux):
        groupes = {"darija": [r for r in normaux if r["variete"]], "autres": [r for r in normaux if not r["variete"]]}
        for nom, g in groupes.items():
            print(f"    dont {nom:<8}: {sum(r in utiles for r in g)}/{len(g)} utiles, "
                  f"{sum(not r['reponse']['refus'] for r in g)}/{len(g)} repondues")
    if repondus:
        prec = [citation_precision(set(r["articles_cites"]), r["sources"]) for r in repondus]
        rapp = [citation_rappel(set(r["articles_cites"]), r["sources"]) for r in repondus]
        m, b, h = bootstrap_ic(prec)
        print(f"  precision des citations      : {m:.3f} [{b:.3f}, {h:.3f}]  (sur les reponses donnees)")
        m, b, h = bootstrap_ic(rapp)
        print(f"  rappel des citations         : {m:.3f} [{b:.3f}, {h:.3f}]")
        print(f"  reponses sans citation       : {sum(not r['articles_cites'] for r in repondus)}/{len(repondus)}")
        print(f"  citations inventees          : {sum(r['reponse']['citations_inventees'] for r in repondus)}")
    calculs = [r for r in resultats if r["calcul_attendu"]]
    for r in calculs:
        outils = [c["outil"] for c in r["reponse"]["appels_outils"]]
        print(f"  calcul {r['id']} : attendu {r['calcul_attendu']:,.0f} DH,"
              f" {'correct' if calcul_correct(r) else 'FAUX ou absent'} (outils appeles {outils})")

    sortie = RESULTATS / f"generation_{a.split}_{llm.nom.replace(':', '_')}.json"
    sortie.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nreponses completes : {sortie.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
