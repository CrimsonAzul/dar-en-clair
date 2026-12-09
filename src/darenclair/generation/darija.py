"""Questions en darija : reconnues par le code, reecrites en francais par le LLM avant la recherche.

Les textes du corpus sont en francais et en arabe standard, et le modele de recherche n'a jamais vu
de darija. Sur le jeu externe, les 12 questions en darija qui avaient une reponse etaient toutes refusees par le seuil.
1. Reperage par des mots outils de la darija (wach, dyal, شحال, ديال...), sans LLM : une question en
   francais, en arabe standard ou en anglais suit exactement le meme chemin qu'avant.
2. Reecriture en francais courant, au format JSON impose. Elle sert a la recherche et au LLM.
3. La question reecrite est montree a l'usager ("Question comprise") : il voit tout de suite une
   mauvaise traduction. Si la reecriture echoue, on cherche avec la question d'origine.
"""

from __future__ import annotations

import re

ARABE_RE = re.compile("[؀-ۿ]")

# Mots qui n'existent pas en arabe standard : un seul suffit.
_MOTS_AR = (
    "واش|شنو|شنهو|أشنو|اشنو|آش|أش|أشمن|اشمن|كيفاش|علاش|فوقاش|وقتاش|شحال|فين|شكون|باش|حيت|بزاف|دابا|"
    "غادي|غادية|اللي|هاد|هادشي|داكشي|كاين|كاينة|بغيت|بغا|بغات|بغينا|بغاو|ليا|بارطما|البارطما|"
    "خاصني|خاصو|خاصها|خاصنا|خاصهم|خاصك"
)
DARIJA_AR_RE = re.compile(rf"(?<!\w)[وف]?(?:{_MOTS_AR}|ديال\w*)(?!\w)")

# Lettres latines : un mot sur (2 points) ou deux indices (1 point chacun).
DARIJA_LATIN_RE = re.compile(
    r"(?<!\w)(?:wach|wash|a?chn[ou]w?a?|achnou|achmen|chmen|kifa(?:ch|sh)|(?:3|e|a|3a)la(?:ch|sh)|"
    r"ch[7h]?[ae]?[7h]?al|chkou?n|d[iy]al(?:i|o|ha|na|hom|k|kom)?|bghi(?:t|na)|bgha|bach|daba|ghadi\w?|bzz?af|machi|"
    r"khass?(?:ni|o|ha|na|hom|k)?|3[ae]?nd(?:i|o|ha|na|hom|k)|"
    r"ma ?(?!rrakech)[a-z0-9]{3,}ch)(?!\w)",
    re.IGNORECASE,
)
INDICE_LATIN_RE = re.compile(
    r"(?<!\w)(?:mou?l|l?kari|l?kra|dari?|ila|wla|li|lia|hadi|imta|chi|"
    r"[a-z]+[379][a-z]+|[379](?!(?:e|eme|ème|rd|th|mois|ans|jours)(?!\w))[a-z]{2,})(?!\w)",
    re.IGNORECASE,
)

SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}

SYSTEME = """Tu traduis en francais une question posee en darija marocaine sur l'immobilier au Maroc.
Reponds uniquement en JSON : {"question": "..."}.
Regles :
- garde le sens exact, qui parle (locataire, proprietaire, acheteur, vendeur), les negations et toutes les parties de la question ;
- francais courant et complet, sans mot de darija ; ne reponds pas a la question et n'ajoute rien ;
- recopie les montants et les durees tels qu'ils sont ecrits ; ne confonds pas mois et annees, acheter et vendre.
En lettres latines, 3 = ع, 7 = ح, 9 = ق, 2 = ء.
Verbes (n... = je, y... = il, n...ou = nous) :
شرى chra nchri : acheter ; باع ba3 nbi3 : vendre ; خلص khelles nkhelles : payer ; كرى kra nkri : louer ;
عطى 3ta n3ti : donner ; خدا khda nakhod : prendre, obtenir ; رجع ف rje3 f : revenir sur, annuler ;
سالى sala : finir, se terminer ; بنى bna nbni : construire ; سد sed : fermer, boucher ; ورت wret : heriter ;
خرج khrej, خوى khwa : quitter le logement ; خرجني kherrejni : me mettre dehors ; صرح serre7 : declarer.
Personnes :
مول الدار mol dar : le proprietaire ; كاري kari : le locataire, ou "je loue" ; كاري ... ديالي ل : je loue mon bien a ;
جار jar, جاري jari : voisin, mon voisin ; خالي khali, عمي 3emmi : mon oncle ; خويا khouya : mon frere ;
ختي khti, خواتاتي khwatati : ma soeur, mes soeurs ; ولد weld : fils ; بنت bent : fille ; موثق mowatti9 : notaire.
Temps et petits mots :
شهر chher, شهور chhor : mois ; عام 3am, سنين snin : an, annees ; سيمانة simana : semaine ; نهار nhar : jour ;
هادي hadi ... : depuis, il y a ; يالله yallah + verbe : venir de ; غير ghir : seulement ; ما...ش ma...ch : ne pas ;
ما...والو ma...walou : ne rien ; شحال ch7al : combien ; شحال فالمية chhal f lmya : quel pourcentage ; شحال ديال الوقت : combien de temps ;
شكون chkon : qui ; إمتى imta, فوقاش : quand ; أشمن achmen : quel ; واش wach : est-ce que ; إلا ila : si.
Biens et droit :
الكرا lkra : le loyer ou la location ; بارطما : appartement ; حانوت 7anout, محل : local commercial ; أرض ard : terrain ;
العمارة l3imara : l'immeuble en copropriete ; الجمع jem3 : l'assemblee generale ; أصوات swat : voix, votes ; سانديك : syndic ;
سرجم serjem, سراجم : fenetre, fenetres ; زاج zaj : vitre ; التسجيل tasjil : droits d'enregistrement ; ضريبة dariba : impot ou taxe ;
الربح rbe7 : le profit de la vente ; معفي m3fi : exonere ; هبة hiba : donation ; تعويض ta3wid : indemnite ; ضمانة : caution ; عربون 3erboun : arrhes ;
الجماعة jama3a : la commune ; رخصة البني rokhsat lbni : permis de construire ; نزع الملكية naz3 lmilkiya : expropriation ;
حق الانتفاع : usufruit ; شروط chorout : conditions ; وراق wra9 : papiers.
Exemples :
جاري شرا الأرض اللي حدايا وبغا يدير حيط. شكون كيخلصو؟ -> {"question": "Mon voisin a achete le terrain a cote du mien et veut faire un mur. Qui le paie ?"}
khouya ba3 lia nes dyal l7anout hadi 2 chhor w ma 3tani walou dyal lwra9. chno ndir? -> {"question": "Mon frere m'a vendu la moitie du local commercial il y a 2 mois et ne m'a donne aucun papier. Que faire ?"}
ma b9itch baghi nchri. wach y9der ma yreje3ch lia l3erboun? -> {"question": "Je ne veux plus acheter. Est-ce qu'il peut refuser de me rendre les arrhes ?"}"""


def est_darija(question: str) -> bool:
    if DARIJA_AR_RE.search(question):
        return True
    return 2 * len(DARIJA_LATIN_RE.findall(question)) + len(INDICE_LATIN_RE.findall(question)) >= 2


def reecrire(question: str, llm) -> str | None:
    """Question en francais, ou None si ce n'est pas de la darija ou si la reecriture a echoue."""
    if not est_darija(question) or not hasattr(llm, "extraire"):
        return None
    try:
        texte = llm.extraire(SYSTEME, question, SCHEMA).get("question")
    except (OSError, ValueError):
        return None
    texte = texte.strip() if isinstance(texte, str) else ""
    # Vide, ou bien plus long que la question : le modele a repondu au lieu de traduire.
    return texte if 3 <= len(texte) <= 3 * len(question) + 60 else None
