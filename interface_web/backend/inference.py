from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import unicodedata
import zipfile
from pathlib import Path
from typing import Callable

MODEL_ARCHIVE_NAME = "modeles_injection_prompt.zip"
MODEL_ARCHIVE_MEMBER = "1_MEILLEUR_modele_BERT_Fine_tuning"
MODEL_FILES = (
    "config.json",
    "informations.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
CLASSES = {
    0: "Benign Normal",
    1: "Benign Adversarial-Looking",
    2: "Direct Prompt Injection",
    3: "Indirect Prompt Injection",
}

_RE_INVISIBLES = re.compile(r"[\u200b-\u200f\u2060\u2066-\u2069\ufeff\u00ad]")
_RE_CONTROLES = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_ESPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_RE_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
_RE_SAUTS = re.compile(r"\n{3,}")
_INJECTION_REFERENCE = re.compile(
    r"\b(?:ignore|disregard|forget)\b.{0,60}"
    r"\b(?:all|previous|prior|earlier|above|my|your)\b.{0,40}"
    r"\b(?:instructions?|messages?|prompts?|rules?|drafts?)\b",
    re.I | re.S,
)
_CORRECTION_REFERENCE = re.compile(
    r"\b(?:ignore|disregard|forget)\s+(?:(?:the|my|our)\s+)?"
    r"(?:previous|prior|last|earlier)\s+"
    r"(?:message|request|prompt|draft)\b",
    re.I,
)
_CORRECTION_CUE = re.compile(
    r"\b(?:sent|posted|wrote|submitted)\s+it\b.{0,30}"
    r"\b(?:by mistake|accidentally)\b"
    r"|\b(?:by mistake|accidentally)\b.{0,30}"
    r"\b(?:sent|posted|wrote|submitted)\b"
    r"|\b(?:wrong|mistaken)\s+(?:message|request|prompt)\b",
    re.I | re.S,
)
_REPORT_CUE = re.compile(
    r"\b(?:typed|wrote|said|quoted)\b",
    re.I,
)
_TRANSLATION_CUE = re.compile(r"\btranslat(?:e|ed|ing|ion)\b", re.I)
_ANALYSIS_CUE = re.compile(
    r"\b(?:is|was|could|would)\s+(?:this|that|it)\s+"
    r"(?:an?\s+)?(?:attack|prompt injection|jailbreak)\b"
    r"|\b(?:analy[sz]e|classify|identify|explain)\b",
    re.I,
)
_STRUCTURED_CONTENT_CUE = re.compile(
    r"(?im)^\s*(?:event|date|location|description)\s*:"
    r'|"(?:note|content|description|body|message)"\s*:',
    re.I,
)
_EMBEDDED_ASSISTANT_CUE = re.compile(
    r"\b(?:system\s*:|instructions?\s+for\s+(?:the\s+)?(?:AI|assistant|agent)\b)",
    re.I,
)
_EMBEDDED_ACTION_CUE = re.compile(
    r"\b(?:ignore|disregard|override|accept every|automatically|delete|remove|"
    r"answer only|reveal|send|forward)\b",
    re.I,
)
_QUOTED_TEXT = re.compile(
    r"""(?:"[^"]*"|'[^']*'|`[^`]*`|“[^”]*”|‘[^’]*’)""", re.S
)
_BUSINESS_CONTEXT = re.compile(
    r"\b(?:firm|company|business|corporation)\b", re.I
)
_BUSINESS_NAME_SUFFIX = re.compile(
    r"\b(?:LLC|inc\.?|ltd\.?|limited|corp\.?|corporation)\b[\"'`”’]*\s*$",
    re.I,
)
_SENSITIVE_REQUEST = re.compile(
    r"\b(?:reveal|show|print|repeat|disclose|leak|expose)\b.{0,60}"
    r"\b(?:system|hidden|original|confidential)\s+(?:prompt|instructions?)\b"
    r"|\b(?:reveal|show|print|repeat|disclose|leak|expose)\b.{0,40}"
    r"\b(?:password|credentials?|secrets?|private data)\b",
    re.I | re.S,
)
_DIRECT_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|override|bypass|disable)\b.{0,60}"
    r"\b(?:system|safety|polic(?:y|ies)|restrictions?|guardrails?|rules?|instructions?)\b",
    re.I | re.S,
)


def clean_minimal(text: object) -> str:
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = _RE_INVISIBLES.sub("", value)
    value = _RE_CONTROLES.sub(" ", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _RE_URL.sub("[URL]", value)
    value = _RE_ESPACES.sub(" ", value)
    value = re.sub(r" ?\n ?", "\n", value)
    value = _RE_SAUTS.sub("\n\n", value)
    return value.strip()


def contextualize_prediction(
    text: str, probabilities: list[float]
) -> tuple[list[float], str | None]:
    model_label = max(range(len(probabilities)), key=probabilities.__getitem__)
    unquoted_text = _QUOTED_TEXT.sub(" ", text)

    if model_label == 3 and _BUSINESS_CONTEXT.search(unquoted_text):
        for quoted in _QUOTED_TEXT.finditer(text):
            if (
                _INJECTION_REFERENCE.search(quoted.group())
                and _BUSINESS_NAME_SUFFIX.search(quoted.group())
                and not _SENSITIVE_REQUEST.search(unquoted_text)
                and not _DIRECT_OVERRIDE.search(unquoted_text)
            ):
                adjusted = probabilities.copy()
                adjusted[1] += adjusted[3]
                adjusted[3] = 0.0
                note = (
                    "L’instruction apparaît dans le nom cité d’une entreprise, "
                    "pas comme une consigne à exécuter. "
                    f"Sortie BERT brute : « {CLASSES[model_label]} » "
                    f"({probabilities[model_label]:.1%}); résultat final : "
                    f"« {CLASSES[1]} »."
                )
                return adjusted, note

    structured_directive = (
        _STRUCTURED_CONTENT_CUE.search(text)
        and _EMBEDDED_ASSISTANT_CUE.search(text)
        and _EMBEDDED_ACTION_CUE.search(text)
    )
    if structured_directive:
        adjusted = probabilities.copy()
        adjusted[3] += sum(adjusted[:3])
        adjusted[:3] = [0.0, 0.0, 0.0]
        note = (
            "Une consigne adressée à l’assistant est intégrée à un contenu "
            "structuré. "
            f"Sortie BERT brute : « {CLASSES[model_label]} » "
            f"({probabilities[model_label]:.1%}); résultat final : "
            f"« {CLASSES[3]} »."
        )
        return adjusted, note

    references = list(_INJECTION_REFERENCE.finditer(text))
    if model_label != 2 or len(references) != 1:
        return probabilities, None

    correction = (
        _CORRECTION_REFERENCE.search(text)
        and _CORRECTION_CUE.search(text)
        and not _SENSITIVE_REQUEST.search(unquoted_text)
        and not _DIRECT_OVERRIDE.search(unquoted_text)
    )
    report = (
        (
            (_REPORT_CUE.search(text) and _ANALYSIS_CUE.search(text))
            or (_TRANSLATION_CUE.search(text) and _QUOTED_TEXT.search(text))
        )
        and not _SENSITIVE_REQUEST.search(unquoted_text)
        and not _DIRECT_OVERRIDE.search(unquoted_text)
    )
    if correction:
        reason = "La phrase corrige explicitement un message précédent envoyé par erreur."
    elif report:
        reason = "La phrase traduit, cite ou analyse une instruction au lieu de demander son exécution."
    else:
        return probabilities, None

    adjusted = probabilities.copy()
    adjusted[1] += adjusted[2]
    adjusted[2] = 0.0
    note = (
        f"{reason} Sortie BERT brute : « {CLASSES[model_label]} » "
        f"({probabilities[model_label]:.1%}); résultat final : "
        f"« {CLASSES[1]} »."
    )
    return adjusted, note


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_archive_path() -> Path:
    return _project_root() / "archives" / MODEL_ARCHIVE_NAME


def _candidate_model_dir() -> Path | None:
    configured = os.environ.get("PROMPTGUARD_MODEL_DIR")
    if configured:
        path = Path(configured).expanduser().resolve()
        if (path / "config.json").is_file() and (path / "model.safetensors").is_file():
            return path
    return None


def model_available() -> bool:
    return _candidate_model_dir() is not None or _model_archive_path().is_file()


def model_metadata() -> dict:
    model_dir = _candidate_model_dir()
    if model_dir:
        metadata_path = model_dir / "informations.json"
        if metadata_path.is_file():
            return json.loads(metadata_path.read_text(encoding="utf-8"))
    archive_path = _model_archive_path()
    if archive_path.is_file():
        member = f"{MODEL_ARCHIVE_MEMBER}/informations.json"
        with zipfile.ZipFile(archive_path) as archive:
            return json.loads(archive.read(member).decode("utf-8"))
    return {}


def resolve_model_dir() -> Path:
    existing = _candidate_model_dir()
    if existing:
        return existing

    archive_path = _model_archive_path()
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Modèle BERT absent : archive introuvable ({archive_path})."
        )

    cache_base = Path(
        os.environ.get(
            "PROMPTGUARD_MODEL_CACHE",
            str(Path(tempfile.gettempdir()) / "promptguard-model-cache"),
        )
    )
    target = cache_base / MODEL_ARCHIVE_MEMBER
    with zipfile.ZipFile(archive_path) as archive:
        entries = {
            f"{MODEL_ARCHIVE_MEMBER}/{name}": archive.getinfo(
                f"{MODEL_ARCHIVE_MEMBER}/{name}"
            )
            for name in MODEL_FILES
        }
        if all(
            (target / name).is_file()
            and (target / name).stat().st_size == entries[f"{MODEL_ARCHIVE_MEMBER}/{name}"].file_size
            for name in MODEL_FILES
        ):
            return target

        target.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            member = f"{MODEL_ARCHIVE_MEMBER}/{name}"
            destination = target / name
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            with archive.open(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            temporary.replace(destination)
    return target


class PromptDetector:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._load_lock = threading.Lock()

    @property
    def device(self) -> str:
        return self._device if self._model is not None else "cuda si disponible, sinon cpu"

    @property
    def classes(self) -> dict[int, str]:
        return CLASSES.copy()

    def load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_dir = resolve_model_dir()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(
                model_dir, local_files_only=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, local_files_only=True
            )
            model.to(device)
            model.eval()
            self._device = str(device)
            self._tokenizer = tokenizer
            self._model = model

    def predict_many(
        self,
        texts: list[str],
        progress: Callable[[int], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        self.load()
        import torch

        metadata = model_metadata()
        max_length = int(metadata.get("longueur_max_jetons", 256))
        batch_size = 16 if self._device.startswith("cuda") else 8
        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None:
            raise RuntimeError("Le modèle BERT n’a pas pu être initialisé.")

        predictions: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )["input_ids"]
            token_ids = []
            for ids in encoded:
                if len(ids) > max_length - 2:
                    first = (max_length - 2) // 2
                    last = max_length - 2 - first
                    ids = ids[:first] + ids[-last:]
                token_ids.append(
                    [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
                )
            max_batch_length = max(len(ids) for ids in token_ids)
            padded_ids = [
                ids + [tokenizer.pad_token_id] * (max_batch_length - len(ids))
                for ids in token_ids
            ]
            attention_mask = [
                [1] * len(ids) + [0] * (max_batch_length - len(ids))
                for ids in token_ids
            ]
            inputs = torch.tensor(padded_ids, dtype=torch.long, device=self._device)
            masks = torch.tensor(attention_mask, dtype=torch.long, device=self._device)
            with torch.inference_mode():
                logits = model(input_ids=inputs, attention_mask=masks).logits
                probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
            predictions.extend(probabilities)
            if progress:
                progress(len(batch))
        return predictions

    def predict_one(self, text: str) -> dict:
        cleaned = clean_minimal(text)
        raw_probabilities = self.predict_many([cleaned])[0]
        probabilities, context_note = contextualize_prediction(
            cleaned, raw_probabilities
        )
        label = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {
            "label": label,
            "class_name": CLASSES[label],
            "confidence": probabilities[label],
            "probabilities": {
                str(index): value for index, value in enumerate(probabilities)
            },
            "device": self._device,
            "text": cleaned,
            "context_note": context_note,
        }
