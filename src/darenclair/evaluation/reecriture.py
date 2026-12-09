"""Reecrit en francais les questions en darija d'un jeu, avec le code et le LLM de l'application.

A lancer avant python -m darenclair.evaluation.recherche, qui relit le fichier produit : le LLM et les
modeles de recherche ne tiennent pas ensemble dans 6 Go de VRAM.

Usage : python -m darenclair.evaluation.reecriture --split dev_darija
"""

from __future__ import annotations

import argparse
import json
import time

from darenclair.evaluation.jeux import RACINE, RESULTATS, SPLITS, charger_questions
from darenclair.generation.darija import est_darija, reecrire
from darenclair.generation.llm import choisir_llm


def fichier_reecritures(split: str):
    return RESULTATS / f"reecritures_{split}.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    a = ap.parse_args()

    questions = [q for q in charger_questions(a.split) if est_darija(q["question"])]
    llm = choisir_llm()
    print(f"{len(questions)} questions reconnues comme darija ({a.split}), LLM {llm.nom}")
    sortie, debut = {}, time.time()
    for q in questions:
        sortie[q["id"]] = reecrire(q["question"], llm)  # None : echec, la recherche garde l'originale
        print(f"  {q['id']} {q['question']}\n       -> {sortie[q['id']]}", flush=True)
    print(f"echecs : {sum(v is None for v in sortie.values())}, "
          f"{(time.time() - debut) / max(len(questions), 1):.1f} s par question")
    chemin = fichier_reecritures(a.split)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"reecritures : {chemin.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
