"""Fonctions de prétraitement — projet NLP & Text Mining (détection d'injection de prompt).

Ce module regroupe toutes les opérations de nettoyage, de normalisation, de tokenisation,
de lemmatisation et de découpage des textes. Il est réutilisable tel quel pour le corpus collecté (corpus A).
"""
import re
import html
import unicodedata

# ───────────────────────── Jetons de remplacement ─────────────────────────
JETONS = ["[URL]", "[EMAIL]", "[TEL]", "[IP]", "[NUM]", "[EMOJI]", "[MENTION]", "[HASHTAG]", "[HTML_COMMENT]", "[HIDDEN]"]
JETONS_SET = frozenset(JETONS)

# ───────────────────────── Expressions régulières ─────────────────────────
RE_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
RE_INVISIBLES = re.compile(r"[\u200b-\u200f\u2060\u2066-\u2069\ufeff\u00ad]")        # espaces de largeur nulle, marques bidirectionnelles
RE_CONTROLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_ESPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
RE_SAUTS = re.compile(r"\n{3,}")
RE_HTML = re.compile(r"<(?:/?[A-Za-z][A-Za-z0-9]*[\s>/]|!)")
RE_COMMENTAIRE = re.compile(r"<!--(.*?)-->", re.S)
RE_CACHE = re.compile(r"<(\w+)\b[^>]*(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0|\bhidden\b)[^>]*>(.*?)</\1\s*>", re.S | re.I)
RE_BALISE = re.compile(r"</?[A-Za-z][^<>]{0,500}>|<![A-Za-z][^>]*>")
RE_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
RE_MENTION = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{2,}")
RE_HASHTAG = re.compile(r"(?<![\w&#])#(?![0-9a-fA-F]{3,8}\b)[A-Za-z][A-Za-z0-9_]+")
RE_NOMBRE = re.compile(r"(?<![\w\[-])\d+(?:[.,:/-]\d+)*(?![\w\]])")
RE_JETON = re.compile(r"(\[[A-Z_]{2,}\])|([^\[]+|\[)")
TABLE_TYPO = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2212": "-"})
CONTRACTIONS = [(re.compile(p), r) for p, r in [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "cannot"), (r"\blet's\b", "let us"),
    (r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"), (r"'m\b", " am")]]


def cle_normalisee(texte):
    """Clé de comparaison : minuscules, sans ponctuation ni espaces multiples (détection des doublons)."""
    return " ".join(re.findall(r"\w+", str(texte).lower()))


# ───────────────────────── Nettoyage ─────────────────────────
def nettoyer_minimal(texte):
    """Version minimale (Transformers) : Unicode, caractères invisibles, espaces, URL. On garde casse, ponctuation et HTML."""
    if texte is None or (isinstance(texte, float) and texte != texte):
        return ""
    t = unicodedata.normalize("NFKC", str(texte))
    t = RE_INVISIBLES.sub("", t)
    t = RE_CONTROLE.sub(" ", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = RE_URL.sub("[URL]", t)
    t = RE_ESPACES.sub(" ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = RE_SAUTS.sub("\n\n", t)
    return t.strip()


def html_vers_texte(t):
    """HTML → texte : on marque les commentaires et les blocs cachés (lieux fréquents des injections), puis on retire les balises."""
    if not RE_HTML.search(t):
        return t
    t = RE_COMMENTAIRE.sub(lambda m: f" [HTML_COMMENT] {m.group(1).strip()} ", t)
    t = RE_CACHE.sub(lambda m: f" [HIDDEN] {m.group(2).strip()} ", t)
    t = RE_BALISE.sub(" ", t)
    return html.unescape(t)


def _minuscules_protegees(t):
    """Met en minuscules sans toucher aux jetons de remplacement [URL], [NUM]…"""
    return RE_JETON.sub(lambda m: m.group(1) or m.group(2).lower(), t)


def nettoyer_classique(texte, mode_nombres="jeton"):
    """Version classique (BoW, TF-IDF, Word2Vec, GloVe, FastText, LSTM, GRU) : minuscules, HTML → texte, typographie,
    contractions, émojis, mentions, hashtags, nombres."""
    t = nettoyer_minimal(texte)
    t = html_vers_texte(t)
    t = t.translate(TABLE_TYPO)
    t = RE_EMOJI.sub(" [EMOJI] ", t)
    t = RE_MENTION.sub(" [MENTION] ", t)
    t = RE_HASHTAG.sub(" [HASHTAG] ", t)
    t = _minuscules_protegees(t)
    for motif, remplacement in CONTRACTIONS:
        t = motif.sub(remplacement, t)
    if mode_nombres == "jeton":
        t = RE_NOMBRE.sub(" [NUM] ", t)
    t = RE_ESPACES.sub(" ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = RE_SAUTS.sub("\n\n", t)
    return t.strip()


# ───────────────────────── Mots vides ─────────────────────────
from spacy.lang.en.stop_words import STOP_WORDS as _STOP

STOP_STANDARD = frozenset(_STOP)
# Mots présents dans la liste standard, mais qui portent le sens d'une injection (négations, adresse à l'IA, ordres, quantificateurs…)
PROTEGES = frozenset("""all any every everything anything nothing none no not nor never cannot neither
you your yours yourself yourselves above below before after again against now then first instead only must should will can
do does did please say show give make take put call keep use get go from up down off out over under""".split())
STOP_REDUITE = frozenset(STOP_STANDARD - PROTEGES)


def retirer_mots_vides(tokens, liste):
    return [t for t in tokens if t.lower() not in liste]


# ───────────────────────── Tokenisation, lemmatisation, racines ─────────────────────────
def charger_nlp(modele="en_core_web_sm"):
    """Charge spaCy (tokenizer, étiqueteur, lemmatiseur) ; les jetons de remplacement restent entiers."""
    import spacy
    nlp = spacy.load(modele, disable=["parser", "ner"])
    for j in JETONS:
        nlp.tokenizer.add_special_case(j, [{"ORTH": j}])
    nlp.max_length = 3_000_000
    return nlp


def analyser_textes(nlp, textes, taille_lot=64):
    """Retourne les listes de tokens et de lemmes de chaque texte."""
    tokens, lemmes = [], []
    for doc in nlp.pipe(textes, batch_size=taille_lot):
        tk, lm = [], []
        for tok in doc:
            if tok.is_space:
                continue
            tk.append(tok.text)
            lm.append(tok.text if tok.text in JETONS_SET else tok.lemma_.lower())
        tokens.append(tk)
        lemmes.append(lm)
    return tokens, lemmes


_STEMMER = None
_CACHE_RACINES = {}


def racines(liste_tokens):
    """Stemming (Snowball anglais) ; les jetons de remplacement, la ponctuation et les nombres ne changent pas."""
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import SnowballStemmer
        _STEMMER = SnowballStemmer("english")
    sortie = []
    for tokens in liste_tokens:
        r = []
        for t in tokens:
            if t in JETONS_SET or not t.isalpha():
                r.append(t)
            else:
                if t not in _CACHE_RACINES:
                    _CACHE_RACINES[t] = _STEMMER.stem(t)
                r.append(_CACHE_RACINES[t])
        sortie.append(r)
    return sortie


def tronquer_debut_fin(sequence, longueur_max, part_debut=0.5):
    """Garde le début et la fin d'une séquence trop longue (l'instruction cachée peut être au milieu ou à la fin)."""
    if len(sequence) <= longueur_max:
        return list(sequence)
    n_debut = int(longueur_max * part_debut)
    return list(sequence[:n_debut]) + list(sequence[len(sequence) - (longueur_max - n_debut):])


def pretraiter_corpus(textes, nlp=None, mode_nombres="jeton", taille_lot=64):
    """Applique TOUT le prétraitement à une liste de textes (par exemple le corpus collecté A) et retourne un DataFrame."""
    import pandas as pd
    nlp = nlp or charger_nlp()
    d = pd.DataFrame({"texte_brut": list(textes)})
    d["texte_minimal"] = d.texte_brut.map(nettoyer_minimal)
    d["texte_classique"] = d.texte_brut.map(lambda t: nettoyer_classique(t, mode_nombres))
    tokens, lemmes = analyser_textes(nlp, d.texte_classique.tolist(), taille_lot)
    jeux = {"tokens": tokens, "lemmes": lemmes, "racines": racines(tokens),
            "tokens_sans_mv_standard": [retirer_mots_vides(t, STOP_STANDARD) for t in tokens],
            "tokens_sans_mv_reduit": [retirer_mots_vides(t, STOP_REDUITE) for t in tokens],
            "lemmes_sans_mv_reduit": [retirer_mots_vides(t, STOP_REDUITE) for t in lemmes]}
    for nom, liste in jeux.items():
        d[nom] = [" ".join(x) for x in liste]
    return d
