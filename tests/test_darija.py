"""Darija : reperage par le code, reecriture par un LLM factice, puis meme chemin que le francais."""

import json
from pathlib import Path

import pytest
from test_pipeline import CHUNKS, FauxLLM, recherche

from darenclair.evaluation.jeux import charger_questions
from darenclair.generation.darija import est_darija, reecrire
from darenclair.generation.prompt import HORS_CORPUS, MESSAGES_REFUS, langue_question
from darenclair.generation.repondre import generer, repondre

EN_FRANCAIS = "Le proprietaire peut-il demander trois mois de caution ?"


class FauxLLMDarija(FauxLLM):
    """Rend la reecriture pour le schema a un champ "question", sinon l'extraction de calcul."""

    def __init__(self, texte, reecriture, extraction=None):
        super().__init__(texte)
        self.reecriture, self.extraction = reecriture, extraction or {"calcul": "aucun"}
        self.reecritures_demandees = 0

    def extraire(self, systeme, texte, schema):
        if "question" in schema["properties"]:
            self.reecritures_demandees += 1
            if isinstance(self.reecriture, Exception):
                raise self.reecriture
            return {"question": self.reecriture}
        self.extrait_de = texte
        return self.extraction


@pytest.mark.parametrize("question", [
    "واش مول الدار يقدر يزيد فالكرا؟",
    "شحال ديال الضمانة خاصني نعطي؟",
    "wach mol dar y9der yzid f lkra?",
    "Mon propriétaire m'a dit khrej, chno ndir ?",
    "jari khda 9eddam dari",  # aucun mot sur, deux indices
])
def test_darija_reperee(question):
    assert est_darija(question)


@pytest.mark.parametrize("question", [
    "Mon propriétaire à Marrakech peut-il augmenter le loyer ?",
    "J'habite au 3ème étage depuis 7ans, qui paie l'ascenseur ?",
    "Les biens pour les dialyses sont-ils exonérés de TVA ?",
    "Can my landlord raise the rent on the 3rd year?",
    "هل يمكن للمكري أن يرفع الوجيبة الكرائية كل سنة؟",
])
def test_francais_anglais_arabe_standard_inchanges(question):
    assert not est_darija(question)
    llm = FauxLLMDarija("x", "jamais demandee")
    assert reecrire(question, llm) is None and llm.reecritures_demandees == 0


def test_jeux_dev():
    # Aucune question fr, ar ou en reperee a tort : leur chemin, donc leurs chiffres, ne changent pas.
    assert not [q["id"] for s in ("dev", "test") for q in charger_questions(s) if est_darija(q["question"])]
    darija = charger_questions("dev_darija")
    assert len(darija) == 40 and all(est_darija(q["question"]) for q in darija)
    # Memes articles attendus que la question dev d'origine : les deux jeux se comparent un a un.
    dev = {q["id"]: q for q in charger_questions("dev")}
    assert all(q["sources"] == dev[q["question_dev"]]["sources"] for q in darija)


def test_recherche_et_llm_recoivent_le_francais():
    llm = FauxLLMDarija("Non, deux mois au plus [S1].", EN_FRANCAIS)
    rep = repondre("wach mol dar y9der ytleb 3 chhor dyal garantie?", recherche(), llm, n=2)
    assert not rep.refus and rep.question_comprise == EN_FRANCAIS  # "caution" n'est que dans la reecriture
    assert EN_FRANCAIS in llm.vu and "wach" not in llm.vu and "en francais simple" in llm.vu


def test_lettres_arabes_reponse_en_arabe():
    llm = FauxLLMDarija(HORS_CORPUS, EN_FRANCAIS)
    rep = repondre("واش مول الدار يقدر يطلب 3 شهور ديال الضمانة؟", recherche(), llm)
    assert "arabe standard" in llm.vu and rep.texte == MESSAGES_REFUS["ar"]
    assert langue_question("wach i can do had chi?") == "fr"  # lettres latines : reponse en francais


@pytest.mark.parametrize("echec", ["", "Bla " * 200, None, TimeoutError()])
def test_reecriture_ratee_on_garde_la_question(echec):
    llm = FauxLLMDarija("x", echec)
    rep = repondre("wach caution dyal 3 chhor 9anouniya?", recherche(), llm)
    assert llm.reecritures_demandees == 1 and rep.question_comprise is None and not rep.refus


def test_calcul_montant_verifie_dans_la_question_d_origine():
    extraction = {"calcul": "impot_revenus_fonciers", "loyer_mensuel": 4000}
    question = "كاري البارطما ديالي ب 4000 درهم فالشهر، شحال ديال الضريبة؟"
    llm = FauxLLMDarija("10 % [S1].", "", extraction)
    rep = generer(question, CHUNKS[:1], [0.9], llm, "Je loue mon appartement 4 000 DH par mois, quel impot ?")
    assert llm.extrait_de.startswith("Je loue")
    assert rep.appels_outils[0]["resultat"]["resultat"]["montant"] == 4_800 and "4 800 درهم" in rep.texte
    # Montant change par la reecriture : absent de l'originale, donc pas de calcul.
    llm = FauxLLMDarija("10 % [S1].", "", extraction)
    rep = generer(question.replace("4000", "40"), CHUNKS[:1], [0.9], llm, "Je loue 4 000 DH par mois, quel impot ?")
    assert rep.appels_outils == []


def test_format_du_jeu_darija():
    lignes = (Path(__file__).parents[1] / "eval" / "questions_darija.jsonl").read_text(encoding="utf-8").splitlines()
    varietes = [json.loads(l)["variete"] for l in lignes]
    assert varietes.count("darija") == varietes.count("darija_latin") == 20
