"""Jeux de questions : quel fichier pour quel split."""

from __future__ import annotations

import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
RESULTATS = RACINE / "eval" / "results"
FICHIERS = {
    "dev": "questions.jsonl",
    "test": "questions.jsonl",
    "dev_darija": "questions_darija.jsonl",     # les questions dev redites en darija : sert a regler
    "externe": "questions_externes.jsonl",      # ne sert a rien regler
}
SPLITS = list(FICHIERS)


def charger_questions(split: str, fichier: Path | None = None) -> list[dict]:
    chemin = fichier or RACINE / "eval" / FICHIERS[split]
    questions = [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in questions if q["split"] == split]
