
import sqlite3
import json
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]

DB_PATH = (
    ROOT / "data" / "processed" / "prediction_history.db"
)


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT,
                predicted_breed TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_predictions TEXT,
                created_at TEXT NOT NULL
            )
        """)


def save_prediction(image_name, predictions):

    initialize_database()

    best = predictions[0]

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO predictions (
                image_name,
                predicted_breed,
                confidence,
                top_predictions,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            image_name,
            best["breed"],
            best["confidence"],
            json.dumps(predictions),
            datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
        ))


def get_prediction_history():

    initialize_database()

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def delete_prediction(prediction_id):

    initialize_database()

    with get_connection() as connection:
        connection.execute(
            "DELETE FROM predictions WHERE id = ?",
            (prediction_id,)
        )
