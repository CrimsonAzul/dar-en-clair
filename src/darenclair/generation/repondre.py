"""Question (reecrite en francais si elle est en darija) -> recherche -> refus ou reponse du LLM
avec citations [S#] -> sources verifiees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from darenclair.evaluation.metrics import SOURCE_RE, citations_inventees
from darenclair.generation import calcul
from darenclair.generation.darija import reecrire
from darenclair.generation.outils import OUTILS, executer
from darenclair.generation.prompt import (
    HORS_CORPUS,
    LANGUE_REPONSE,
    MESSAGES_REFUS,
    SYSTEME,
    langue_question,
    message,
    reference,
)
from darenclair.ingest.parse import Chunk


@dataclass
class Reponse:
    texte: str
    refus: bool
    motif_refus: str | None = None          # "seuil" (score du reranker) ou "llm" (HORS_CORPUS)
    passages: list[dict] = field(default_factory=list)
    appels_outils: list[dict] = field(default_factory=list)
    citations_inventees: int = 0
    question_comprise: str | None = None    # question en darija, telle que reecrite en francais


def numeros_cites(texte: str) -> set[int]:
    return {int(n) for n in SOURCE_RE.findall(texte)}


def calcul_par_le_code(question: str, llm, comprise: str | None = None) -> dict | None:
    """Etapes 1 a 3 de generation/calcul.py : filtre, extraction a format impose, appel d'outil.
    Darija : on extrait de la question reecrite, mais les montants sont verifies dans l'originale."""
    if not calcul.a_calculer(comprise or question) or not hasattr(llm, "extraire"):
        return None
    try:
        extraction = llm.extraire(calcul.SYSTEME, comprise or question, calcul.SCHEMA)
    except (OSError, ValueError):
        return None
    appel = calcul.appel_depuis_extraction(extraction, question)
    if appel is None:
        return None
    nom, arguments = appel
    resultat = executer(nom, arguments)
    if "resultat" not in resultat:
        return None
    return {"outil": nom, "arguments": arguments, "resultat": resultat, "par": "code"}


def generer(question: str, passages: Sequence[Chunk], scores: Sequence[float], llm,
            comprise: str | None = None) -> Reponse:
    """Passages deja choisis (et refus par seuil deja ecarte) : appel du LLM et mise en forme."""
    appel = calcul_par_le_code(question, llm, comprise)
    langue = langue_question(question)
    texte_message = message(comprise or question, passages)
    if comprise:  # le modele lit la question en francais : la langue de la reponse est donnee a part
        texte_message += "\n\n" + LANGUE_REPONSE[langue]
    if appel:
        # Le calcul est deja fait : on ne propose plus d'outil au modele, il ne peut que le reprendre.
        texte_message += "\n\n" + calcul.bloc_pour_le_modele(appel)
    sortie = llm.repondre(SYSTEME, texte_message, [] if appel else OUTILS, executer)
    appels = ([appel] if appel else []) + sortie.appels
    # HORS_CORPUS n'importe ou : le modele ecrit parfois une reponse puis conclut qu'il ne sait pas.
    if not sortie.texte or HORS_CORPUS in sortie.texte:
        return Reponse(MESSAGES_REFUS[langue], True, "llm", appels_outils=appels, question_comprise=comprise)
    texte = sortie.texte
    montant = appel["resultat"]["resultat"]["montant"] if appel else None
    if appel and not calcul.montant_present(texte, montant):
        texte += "\n\n" + calcul.ligne_si_oubli(appel, langue)
    cites = numeros_cites(texte)
    ids = [c.id for c in passages]
    return Reponse(
        texte=texte,
        refus=False,
        passages=[
            {"numero": i, "id": c.id, "article_id": c.article_id, "reference": reference(c),
             "contexte": c.contexte, "langue": c.langue, "texte": c.texte, "score": round(s, 4),
             "cite": i in cites}
            for i, (c, s) in enumerate(zip(passages, scores, strict=True), start=1)
        ],
        appels_outils=appels,
        citations_inventees=citations_inventees(texte, ids),
        question_comprise=comprise,
    )


def refus_seuil(question: str, comprise: str | None = None) -> Reponse:
    return Reponse(MESSAGES_REFUS[langue_question(question)], True, "seuil", question_comprise=comprise)


def repondre(question: str, recherche, llm, domaine: str | None = None, n: int = 5) -> Reponse:
    comprise = reecrire(question, llm)
    resultat = recherche.chercher(comprise or question, domaine)
    if resultat.refus:
        return refus_seuil(question, comprise)
    classes = resultat.classes[:n]
    return generer(question, recherche.passages(resultat, n), [s for _, s in classes], llm, comprise)
