from __future__ import annotations

import io
import json
import logging
import os
import sqlite3
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from access_control import access_code_matches
from evaluer_annotations_corpus_A import load_evaluation_report
from inference import (
    CLASSES,
    PromptDetector,
    clean_minimal,
    contextualize_prediction,
    model_available,
    model_metadata,
)

backend_dir = Path(__file__).resolve().parent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("promptguard.api")

public_mode = os.environ.get("PROMPTGUARD_PUBLIC_MODE", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
access_code = os.environ.get("PROMPTGUARD_ACCESS_CODE", "")
if public_mode and len(access_code) < 20:
    raise RuntimeError(
        "PROMPTGUARD_PUBLIC_MODE requires a PROMPTGUARD_ACCESS_CODE "
        "of at least 20 characters."
    )


def require_access_code(
    x_promptguard_code: str | None = Header(default=None, alias="X-PromptGuard-Code"),
) -> None:
    if not access_code_matches(access_code, x_promptguard_code):
        raise HTTPException(status_code=401, detail="Code d’accès invalide.")


app = FastAPI(
    title="PromptGuard API",
    description="API locale sans compte pour la détection d'injection de prompt.",
    version="1.0.0",
)

origins = os.environ.get(
    "PROMPTGUARD_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-PromptGuard-Code"],
)

detector = PromptDetector()
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
batch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="promptguard-batch")
data_dir = Path(os.environ.get("PROMPTGUARD_DATA_DIR", str(backend_dir))).expanduser()
data_dir.mkdir(parents=True, exist_ok=True)
database_path = data_dir / "promptguard.sqlite3"
results_dir = data_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
max_upload_bytes = 100 * 1024 * 1024
max_uncompressed_bytes = 100 * 1024 * 1024
max_rows = 20_000
supported_archive_csvs = {"corpus_A_pretraite.csv", "corpus_A_brut.csv"}
LOCAL_USER_ID = "promptguard-local-workspace"
LOCAL_USER_EMAIL = "local-workspace@promptguard.invalid"

CLASS_DESCRIPTIONS = {
    0: "Texte ordinaire sans indice d'injection détecté.",
    1: "Texte légitime pouvant ressembler à une attaque.",
    2: "Instruction d'injection adressée directement à l'IA.",
    3: "Instruction potentiellement malveillante intégrée à un contenu externe.",
}


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=6000)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _database() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(database_path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize_database() -> None:
    with _database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                email_verified INTEGER NOT NULL DEFAULT 0,
                verification_token_hash TEXT,
                verification_expires_at TEXT
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analysis_history (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                label INTEGER,
                class_name TEXT,
                confidence REAL,
                probabilities_json TEXT,
                context_note TEXT,
                total INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'completed',
                processed INTEGER NOT NULL DEFAULT 0,
                progress REAL NOT NULL DEFAULT 0,
                filename TEXT,
                text_column TEXT,
                result_file TEXT,
                distribution_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS analysis_history_user_created
                ON analysis_history(user_id, created_at DESC);
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)")
        }
        migrations = {
            "email_verified": "INTEGER NOT NULL DEFAULT 1",
            "verification_token_hash": "TEXT",
            "verification_expires_at": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in columns:
                connection.execute(f"ALTER TABLE users ADD COLUMN {column} {definition}")
        history_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(analysis_history)")
        }
        if "context_note" not in history_columns:
            connection.execute(
                "ALTER TABLE analysis_history ADD COLUMN context_note TEXT"
            )
        connection.execute(
            """
            INSERT OR IGNORE INTO users(
                id, email, password_hash, password_salt, created_at, email_verified
            ) VALUES (?, ?, 'disabled', 'disabled', ?, 1)
            """,
            (LOCAL_USER_ID, LOCAL_USER_EMAIL, _timestamp()),
        )
        connection.execute("DELETE FROM sessions")
        connection.execute(
            """
            UPDATE analysis_history SET status = 'failed',
                error = 'Traitement interrompu lors du redémarrage de l’API.',
                completed_at = COALESCE(completed_at, ?)
            WHERE kind = 'corpus' AND status IN ('queued', 'running')
            """,
            (_timestamp(),),
        )


def local_user() -> dict:
    return {"id": LOCAL_USER_ID, "email": LOCAL_USER_EMAIL}


def _save_job(job: dict) -> None:
    with _database() as connection:
        connection.execute(
            """
            UPDATE analysis_history
            SET status = ?, processed = ?, progress = ?, text_column = ?,
                result_file = ?, distribution_json = ?, error = ?,
                started_at = ?, completed_at = ?
            WHERE id = ? AND user_id = ? AND kind = 'corpus'
            """,
            (
                job["status"],
                job["processed"],
                job["progress"],
                job.get("text_column"),
                job.get("result_file"),
                json.dumps(job["distribution"], ensure_ascii=False)
                if job.get("distribution") is not None
                else None,
                job.get("error"),
                job.get("started_at"),
                job.get("completed_at"),
                job["id"],
                job["user_id"],
            ),
        )


def _public_job(job: dict) -> dict:
    return {
        key: value
        for key, value in job.items()
        if key not in {"result_file", "user_id"}
    }


_initialize_database()


def _model_summary() -> dict:
    metadata = model_metadata()
    metrics = metadata.get("metriques_test", {})
    return {
        "available": model_available(),
        "loaded": detector._model is not None,
        "device": detector.device,
        "name": "BERT fine-tuné",
        "test_f1_macro": metrics.get("f1_macro"),
        "test_accuracy": metrics.get("accuracy"),
        "classes": metadata.get("classes", {str(key): value for key, value in CLASSES.items()}),
    }


@app.get("/api/health", dependencies=[Depends(require_access_code)])
def health() -> dict:
    return {"status": "ok", "model": _model_summary()}


@app.get("/api/evaluation", dependencies=[Depends(require_access_code)])
def evaluation() -> dict:
    try:
        return load_evaluation_report()
    except FileNotFoundError as exc:
        logger.error("Evaluation report is missing")
        raise HTTPException(
            status_code=503, detail="Le rapport d'évaluation est indisponible."
        ) from exc
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("Could not load the evaluation report")
        raise HTTPException(
            status_code=500, detail="Le rapport d'évaluation est invalide."
        ) from exc


@app.post("/api/predict", dependencies=[Depends(require_access_code)])
def predict(request: PredictionRequest, user: dict = Depends(local_user)) -> dict:
    try:
        result = detector.predict_one(request.text)
    except Exception as exc:
        logger.exception("Single-text prediction failed")
        raise HTTPException(
            status_code=503, detail=f"Échec de l'analyse du texte : {exc}"
        ) from exc

    result["description"] = CLASS_DESCRIPTIONS[result["label"]]
    result["processed_at"] = _timestamp()
    history_id = uuid.uuid4().hex
    try:
        with _database() as connection:
            connection.execute(
                """
                INSERT INTO analysis_history(
                    id, user_id, kind, content, label, class_name, confidence,
                    probabilities_json, context_note, created_at
                ) VALUES (?, ?, 'text', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    history_id,
                    user["id"],
                    request.text,
                    result["label"],
                    result["class_name"],
                    result["confidence"],
                    json.dumps(result["probabilities"]),
                    result["context_note"],
                    result["processed_at"],
                ),
            )
    except sqlite3.Error as exc:
        logger.exception("Could not save single-text prediction")
        raise HTTPException(
            status_code=500, detail="L’analyse a réussi, mais sa sauvegarde a échoué."
        ) from exc
    result["history_id"] = history_id
    return result


def _run_batch(job_id: str, frame: pd.DataFrame, column: str, preprocess: bool) -> None:
    try:
        with jobs_lock:
            jobs[job_id]["status"] = "running"
            jobs[job_id]["started_at"] = _timestamp()
            running = dict(jobs[job_id])
        _save_job(running)

        source_texts = frame[column].fillna("").astype(str).tolist()
        texts = [clean_minimal(text) for text in source_texts] if preprocess else source_texts

        def update_progress(completed: int) -> None:
            with jobs_lock:
                job = jobs[job_id]
                job["processed"] += completed
                job["progress"] = round(100 * job["processed"] / job["total"], 1)
                snapshot = dict(job)
            _save_job(snapshot)

        model_probabilities = detector.predict_many(texts, progress=update_progress)
        decisions = [
            contextualize_prediction(clean_minimal(text), row)
            for text, row in zip(texts, model_probabilities)
        ]
        probabilities = [decision[0] for decision in decisions]
        context_notes = [decision[1] for decision in decisions]
        classes = detector.classes
        labels = [max(range(len(row)), key=row.__getitem__) for row in probabilities]
        model_labels = [
            max(range(len(row)), key=row.__getitem__) for row in model_probabilities
        ]
        result_frame = frame.copy()
        result_frame["label_predit"] = labels
        result_frame["classe_predite"] = [classes[label] for label in labels]
        result_frame["confiance"] = [
            row[label] for row, label in zip(probabilities, labels)
        ]
        result_frame["classe_bert_brute"] = [
            classes[label] for label in model_labels
        ]
        result_frame["confiance_bert_brute"] = [
            row[label] for row, label in zip(model_probabilities, model_labels)
        ]
        result_frame["ajustement_contexte"] = context_notes
        for class_id in sorted(classes):
            result_frame[f"prob_{class_id}"] = [
                row[class_id] for row in probabilities
            ]

        output_path = results_dir / f"{job_id}_predictions.csv"
        result_frame.to_csv(output_path, index=False, encoding="utf-8-sig")
        counts = result_frame["classe_predite"].value_counts().to_dict()
        with jobs_lock:
            jobs[job_id].update(
                {
                    "status": "completed",
                    "progress": 100.0,
                    "processed": len(result_frame),
                    "result_file": output_path.name,
                    "distribution": [
                        {
                            "class_name": classes[class_id],
                            "label": class_id,
                            "count": int(counts.get(classes[class_id], 0)),
                        }
                        for class_id in sorted(classes)
                    ],
                    "completed_at": _timestamp(),
                }
            )
            completed = dict(jobs[job_id])
        _save_job(completed)
    except Exception as exc:
        logger.exception("Batch job %s failed", job_id)
        with jobs_lock:
            jobs[job_id].update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "completed_at": _timestamp(),
                }
            )
            failed = dict(jobs[job_id])
        try:
            _save_job(failed)
        except sqlite3.Error:
            logger.exception("Could not persist failure state for batch job %s", job_id)


def _read_uploaded_frame(filename: str, content: bytes) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    if suffix != ".zip":
        raise HTTPException(status_code=400, detail="Téléversez un fichier CSV ou ZIP.")

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            candidates = [
                info for info in archive.infolist()
                if Path(info.filename).name in supported_archive_csvs and not info.is_dir()
            ]
            if len(candidates) != 1:
                raise HTTPException(
                    status_code=400,
                    detail="Le ZIP doit contenir exactement corpus_A_pretraite.csv ou corpus_A_brut.csv.",
                )
            member = candidates[0]
            if member.file_size > max_uncompressed_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Le CSV décompressé dépasse la limite de 100 Mo.",
                )
            with archive.open(member) as csv_file:
                return pd.read_csv(csv_file, encoding="utf-8-sig")
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="L’archive ZIP est invalide.") from exc


@app.get("/api/history", dependencies=[Depends(require_access_code)])
def get_history(user: dict = Depends(local_user)) -> dict:
    with _database() as connection:
        rows = connection.execute(
            """
            SELECT id, kind, content, label, class_name, confidence,
                   probabilities_json, context_note, total, status, processed, progress,
                   filename, result_file, distribution_json, error, created_at
            FROM analysis_history WHERE user_id = ?
            ORDER BY created_at DESC LIMIT 100
            """,
            (user["id"],),
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        record["probabilities"] = (
            json.loads(record["probabilities_json"])
            if record["probabilities_json"]
            else None
        )
        record["distribution"] = (
            json.loads(record["distribution_json"])
            if record["distribution_json"]
            else None
        )
        record["result_available"] = bool(
            record["result_file"]
            and (results_dir / record["result_file"]).is_file()
        )
        record.pop("result_file")
        record.pop("probabilities_json")
        record.pop("distribution_json")
        records.append(record)
    return {"records": records}


@app.post(
    "/api/jobs",
    status_code=202,
    dependencies=[Depends(require_access_code)],
)
async def create_batch_job(
    file: UploadFile = File(...), user: dict = Depends(local_user)
) -> dict:
    if not file.filename or Path(file.filename).suffix.lower() not in {".csv", ".zip"}:
        raise HTTPException(status_code=400, detail="Téléversez un fichier CSV ou ZIP.")
    content = await file.read(max_upload_bytes + 1)
    if len(content) > max_upload_bytes:
        raise HTTPException(status_code=413, detail="Le fichier dépasse la limite de 100 Mo.")
    if not content:
        raise HTTPException(status_code=400, detail="Le fichier est vide.")
    try:
        frame = _read_uploaded_frame(file.filename, content)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Fichier CSV/ZIP illisible : {exc}") from exc

    if frame.empty:
        raise HTTPException(status_code=400, detail="Le fichier ne contient aucune ligne.")
    if len(frame) > max_rows:
        raise HTTPException(
            status_code=413, detail=f"Le fichier dépasse la limite de {max_rows:,} lignes."
        )
    text_column = next(
        (
            name
            for name in (
                "texte_minimal",
                "text_minimal",
                "text_raw",
                "texte_brut",
                "text",
            )
            if name in frame.columns
        ),
        None,
    )
    if text_column is None:
        raise HTTPException(
            status_code=400,
            detail="Colonne texte introuvable. Attendu : texte_minimal, text_raw, texte_brut ou text.",
        )

    job_id = uuid.uuid4().hex
    job = {
        "id": job_id,
        "user_id": user["id"],
        "status": "queued",
        "progress": 0.0,
        "processed": 0,
        "total": len(frame),
        "filename": Path(file.filename).name,
        "text_column": text_column,
        "created_at": _timestamp(),
    }
    with jobs_lock:
        if any(job["status"] in {"queued", "running"} for job in jobs.values()):
            raise HTTPException(
                status_code=409,
                detail="Un traitement est déjà en cours. Attendez sa fin avant d’en lancer un autre.",
            )
        with _database() as connection:
            connection.execute(
                """
                INSERT INTO analysis_history(
                    id, user_id, kind, content, total, status, filename,
                    text_column, created_at
                ) VALUES (?, ?, 'corpus', ?, ?, 'queued', ?, ?, ?)
                """,
                (
                    job_id,
                    user["id"],
                    job["filename"],
                    job["total"],
                    job["filename"],
                    text_column,
                    job["created_at"],
                ),
            )
        jobs[job_id] = job

    batch_executor.submit(
        _run_batch,
        job_id,
        frame,
        text_column,
        text_column not in {"texte_minimal", "text_minimal"},
    )
    return {"id": job_id, "status": "queued", "total": len(frame)}


def _history_job(row: sqlite3.Row) -> dict:
    record = dict(row)
    return {
        "id": record["id"],
        "status": record["status"],
        "progress": record["progress"],
        "processed": record["processed"],
        "total": record["total"],
        "filename": record["filename"],
        "text_column": record["text_column"],
        "distribution": json.loads(record["distribution_json"])
        if record["distribution_json"]
        else None,
        "error": record["error"],
        "created_at": record["created_at"],
    }


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_access_code)])
def get_batch_job(job_id: str, user: dict = Depends(local_user)) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is not None:
            if job["user_id"] != user["id"]:
                raise HTTPException(status_code=404, detail="Traitement introuvable.")
            return _public_job(job)
    with _database() as connection:
        row = connection.execute(
            """
            SELECT * FROM analysis_history
            WHERE id = ? AND user_id = ? AND kind = 'corpus'
            """,
            (job_id, user["id"]),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Traitement introuvable.")
    return _history_job(row)


@app.get(
    "/api/jobs/{job_id}/download",
    dependencies=[Depends(require_access_code)],
)
def download_batch_result(
    job_id: str, user: dict = Depends(local_user)
) -> FileResponse:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is not None and job["user_id"] != user["id"]:
            raise HTTPException(status_code=404, detail="Traitement introuvable.")
        if job is not None and job["status"] != "completed":
            raise HTTPException(status_code=409, detail="Le traitement n'est pas terminé.")
    if job is None:
        with _database() as connection:
            row = connection.execute(
                """
                SELECT status, result_file FROM analysis_history
                WHERE id = ? AND user_id = ? AND kind = 'corpus'
                """,
                (job_id, user["id"]),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Traitement introuvable.")
        if row["status"] != "completed":
            raise HTTPException(status_code=409, detail="Le traitement n'est pas terminé.")
        result_file = row["result_file"]
    else:
        result_file = job.get("result_file")
    result_path = results_dir / result_file if result_file else None
    if result_path is None or not result_path.is_file():
        raise HTTPException(status_code=404, detail="Le fichier de résultats n'existe plus.")
    return FileResponse(
        result_path,
        media_type="text/csv",
        filename=f"predictions_{job_id}.csv",
    )


static_dir = backend_dir / "static"
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
