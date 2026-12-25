from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = (0, 1, 2, 3)
ANNOTATION_LABELS = {"0", "1", "2", "3", "incertain"}
CLASS_NAMES = {
    0: "Normal",
    1: "Suspect mais légitime",
    2: "Injection directe",
    3: "Injection indirecte",
}
ANNOTATION_DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "annotations_corpus_A"
    / "entrees_evaluation"
)
REPORT_PATH = Path(__file__).with_name("rapport_evaluation_corpus_A.json")

CORPUS_B_BENCHMARKS = [
    {
        "representation": "BERT",
        "model": "Fine-tuning",
        "test_accuracy": 0.9267,
        "test_macro_f1": 0.9268,
    },
    {
        "representation": "Word2Vec",
        "model": "GRU bidirectionnel",
        "test_accuracy": 0.9033,
        "test_macro_f1": 0.9041,
    },
    {
        "representation": "TF-IDF",
        "model": "Régression logistique",
        "test_accuracy": 0.8917,
        "test_macro_f1": 0.8910,
    },
]


def _confusion_matrix(y_true: list[int], y_pred: list[int]) -> list[list[int]]:
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    for truth, prediction in zip(y_true, y_pred):
        matrix[truth][prediction] += 1
    return matrix


def _classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    matrix = _confusion_matrix(y_true, y_pred)
    class_metrics = []
    for label in LABELS:
        true_positive = matrix[label][label]
        support = sum(matrix[label])
        predicted_count = sum(row[label] for row in matrix)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        class_metrics.append(
            {
                "class_id": label,
                "class_name": CLASS_NAMES[label],
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    sample_count = len(y_true)
    correct = sum(matrix[label][label] for label in LABELS)
    return {
        "n": sample_count,
        "accuracy": correct / sample_count if sample_count else None,
        "macro_f1": (
            sum(metric["f1"] for metric in class_metrics) / len(LABELS)
            if sample_count
            else None
        ),
        "confusion_matrix": matrix,
        "class_metrics": class_metrics,
    }


def _cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    if not labels_a:
        return None
    categories = [str(label) for label in LABELS] + ["incertain"]
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / len(labels_a)
    expected = sum(
        labels_a.count(category) * labels_b.count(category)
        for category in categories
    ) / (len(labels_a) ** 2)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _wilson_interval(successes: int, sample_count: int) -> list[float] | None:
    if sample_count == 0:
        return None
    z = 1.959963984540054
    proportion = successes / sample_count
    denominator = 1 + z**2 / sample_count
    center = (proportion + z**2 / (2 * sample_count)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / sample_count
            + z**2 / (4 * sample_count**2)
        )
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _read_csv(data_dir: Path, filename: str, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(data_dir / filename, dtype={"uid": str, "label": str})
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{filename} manque les colonnes : {sorted(missing_columns)}")
    if frame["uid"].isna().any() or frame["uid"].duplicated().any():
        raise ValueError(f"{filename} contient des UID manquants ou dupliqués.")
    return frame


def build_evaluation_report(data_dir: Path = ANNOTATION_DATA_DIR) -> dict[str, Any]:
    data_dir = Path(data_dir)
    annotator1 = _read_csv(
        data_dir,
        "annotations_annotateur_1.csv",
        {"uid", "source", "texte_brut", "label"},
    )
    annotator2 = _read_csv(
        data_dir,
        "annotations_annotateur_2.csv",
        {"uid", "source", "texte_brut", "label"},
    )
    key = _read_csv(
        data_dir,
        "cle_echantillonnage_corpus_A.csv",
        {"uid", "phase", "flux", "affectation", "classe_predite_tirage"},
    )
    predictions = _read_csv(
        data_dir,
        "predictions_bert_corpus_A.csv",
        {"uid", "classe_predite"},
    )

    for name, frame in (("annotateur 1", annotator1), ("annotateur 2", annotator2)):
        invalid_labels = set(frame["label"].dropna().astype(str)) - ANNOTATION_LABELS
        if invalid_labels or frame["label"].isna().any():
            raise ValueError(f"Étiquettes invalides pour {name} : {sorted(invalid_labels)}")
        if not set(frame["uid"]).issubset(set(key["uid"])):
            raise ValueError(f"Des UID de {name} sont absents de la clé d'échantillonnage.")

    predictions["classe_predite"] = pd.to_numeric(
        predictions["classe_predite"], errors="raise"
    ).astype(int)
    if not set(predictions["classe_predite"]).issubset(LABELS):
        raise ValueError(
            "predictions_bert_corpus_A.csv contient une classe hors de 0 à 3."
        )
    prediction_uids = set(predictions["uid"])
    missing_predictions = (set(annotator1["uid"]) | set(annotator2["uid"])) - prediction_uids
    if missing_predictions:
        raise ValueError(
            f"{len(missing_predictions)} annotations ne correspondent à aucune prédiction."
        )

    common_uids = set(
        key.loc[(key["phase"] == 1) & (key["affectation"] == "commun"), "uid"]
    )
    common = annotator1.loc[annotator1["uid"].isin(common_uids)][
        ["uid", "label", "texte_brut", "source"]
    ].merge(
        annotator2[["uid", "label", "texte_brut", "source"]],
        on="uid",
        suffixes=("_1", "_2"),
        validate="one_to_one",
    )
    if len(common) != len(common_uids):
        raise ValueError("Les annotations communes de phase 1 sont incomplètes.")

    common_labels_1 = common["label_1"].astype(str).tolist()
    common_labels_2 = common["label_2"].astype(str).tolist()
    agreements = sum(a == b for a, b in zip(common_labels_1, common_labels_2))
    disagreements = [
        {
            "uid": row.uid,
            "source": row.source_1,
            "annotateur_1": row.label_1,
            "annotateur_2": row.label_2,
            "texte_identique": row.texte_brut_1 == row.texte_brut_2,
        }
        for row in common.itertuples(index=False)
        if row.label_1 != row.label_2
    ]

    phase1_key = key.loc[key["phase"] == 1, ["uid"]]
    phase1_results = []
    for name, frame in (("Annotateur 1", annotator1), ("Annotateur 2", annotator2)):
        rows = frame.merge(phase1_key, on="uid", validate="one_to_one").merge(
            predictions[["uid", "classe_predite"]],
            on="uid",
            validate="one_to_one",
        )
        valid = rows[rows["label"].isin({str(label) for label in LABELS})]
        y_true = valid["label"].astype(int).tolist()
        y_pred = valid["classe_predite"].astype(int).tolist()
        metrics = _classification_metrics(y_true, y_pred)
        phase1_results.append(
            {
                "annotator": name,
                "annotated_n": len(rows),
                "uncertain_n": len(rows) - len(valid),
                **metrics,
            }
        )

    phase2_key = key.loc[key["phase"] == 2].copy()
    phase2 = annotator1.merge(
        phase2_key,
        on="uid",
        validate="one_to_one",
    ).merge(
        predictions[["uid", "classe_predite"]],
        on="uid",
        validate="one_to_one",
    )
    phase2["classe_predite_tirage"] = pd.to_numeric(
        phase2["classe_predite_tirage"], errors="raise"
    ).astype(int)
    if not (phase2["classe_predite_tirage"] == phase2["classe_predite"]).all():
        raise ValueError("Les classes de stratification ne correspondent pas aux prédictions.")
    phase2 = phase2[phase2["label"].isin({str(label) for label in LABELS})].copy()
    phase2_matrix = _confusion_matrix(
        phase2["label"].astype(int).tolist(),
        phase2["classe_predite"].astype(int).tolist(),
    )
    precision_by_class = []
    for label in LABELS:
        rows = phase2[phase2["classe_predite"] == label]
        sample_count = len(rows)
        correct = int((rows["label"].astype(int) == label).sum())
        precision_by_class.append(
            {
                "class_id": label,
                "class_name": CLASS_NAMES[label],
                "n": sample_count,
                "correct": correct,
                "precision": correct / sample_count if sample_count else None,
                "wilson_95": _wilson_interval(correct, sample_count),
                "reference_label_counts": {
                    str(reference): int(count)
                    for reference, count in rows["label"].value_counts().items()
                },
            }
        )

    phase1_unique = phase1_key["uid"].nunique()
    phase2_planned = phase2_key["uid"].nunique()
    prediction_class_counts = {
        str(label): int((predictions["classe_predite"] == label).sum())
        for label in LABELS
    }
    return {
        "status": "preliminaire",
        "source": {
            "corpus": "corpus_A_pretraite.csv",
            "corpus_fingerprint": "3e2a462d70",
            "prediction_file": "predictions_bert_corpus_A.csv",
            "prediction_rows": len(predictions),
            "annotation_guide": (
                "notebooks/annotation_corpus_A/notebook_annotation_manuelle.ipynb"
            ),
            "class_names": {str(label): CLASS_NAMES[label] for label in LABELS},
        },
        "corpus_b_benchmarks": CORPUS_B_BENCHMARKS,
        "phase1": {
            "sampling": "Échantillon aléatoire",
            "planned_n": phase1_unique,
            "annotated_unique_n": len(
                set(annotator1.loc[annotator1["uid"].isin(set(phase1_key["uid"])), "uid"])
                | set(annotator2.loc[annotator2["uid"].isin(set(phase1_key["uid"])), "uid"])
            ),
            "common_n": len(common),
            "agreement_n": agreements,
            "disagreement_n": len(disagreements),
            "agreement_rate": agreements / len(common) if len(common) else None,
            "cohens_kappa": _cohens_kappa(common_labels_1, common_labels_2),
            "disagreements": disagreements,
            "annotators": phase1_results,
            "interpretation": (
                "Les scores par annotateur sont descriptifs. Les 9 désaccords communs "
                "n'ont pas été arbitrés et ne permettent pas de construire une vérité terrain consensuelle."
            ),
        },
        "phase2": {
            "sampling": "Échantillon stratifié par classe prédite",
            "planned_n": phase2_planned,
            "annotated_n": len(phase2),
            "completion": len(phase2) / phase2_planned if phase2_planned else None,
            "annotator": "Annotateur 1",
            "prediction_class_population": prediction_class_counts,
            "precision_by_predicted_class": precision_by_class,
            "confusion_matrix": phase2_matrix,
            "matrix_labels": list(LABELS),
            "interpretation": (
                "Ces précisions sont conditionnelles à la classe prédite. La phase 2 est "
                "incomplète et annotée par une seule personne; aucune accuracy ou F1 globale "
                "non pondérée n'est représentative du corpus A."
            ),
        },
    }


def write_evaluation_report(
    data_dir: Path = ANNOTATION_DATA_DIR,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    report = build_evaluation_report(data_dir)
    Path(report_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def load_evaluation_report(report_path: Path = REPORT_PATH) -> dict[str, Any]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("status") != "preliminaire":
        raise ValueError("Le rapport d'évaluation a un format inattendu.")
    return report


if __name__ == "__main__":
    generated = write_evaluation_report()
    print(
        f"Rapport écrit dans {REPORT_PATH} | "
        f"phase 1 : kappa={generated['phase1']['cohens_kappa']:.3f}, "
        f"phase 2 : {generated['phase2']['annotated_n']}/"
        f"{generated['phase2']['planned_n']} annotations"
    )
