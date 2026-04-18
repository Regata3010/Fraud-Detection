from __future__ import annotations

import argparse
import json
import os

import psycopg2

DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS predictions (
        id SERIAL PRIMARY KEY,
        transaction_id VARCHAR(50),
        fraud_probability FLOAT,
        prediction BOOLEAN,
        latency_ms FLOAT,
        model_version VARCHAR(20),
        created_at TIMESTAMP DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS drift_log (
        id SERIAL PRIMARY KEY,
        feature_name VARCHAR(100),
        psi_score FLOAT,
        ks_statistic FLOAT,
        triggered_retrain BOOLEAN,
        logged_at TIMESTAMP DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS model_versions (
        id SERIAL PRIMARY KEY,
        version VARCHAR(20),
        auc FLOAT,
        recall FLOAT,
        fpr FLOAT,
        trigger_reason VARCHAR(50),
        deployed_at TIMESTAMP DEFAULT NOW()
    );
    """,
]


def apply_schema(database_url: str) -> dict[str, object]:
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as cursor:
            for statement in DDL_STATEMENTS:
                cursor.execute(statement)
        conn.commit()
    return {"status": "ok", "tables": ["predictions", "drift_log", "model_versions"]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DigitalOcean PostgreSQL schema setup.")
    parser.add_argument("--db-url", default=os.environ.get("DO_DB_URL"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.db_url:
        raise EnvironmentError("Set --db-url or DO_DB_URL.")
    print(json.dumps(apply_schema(args.db_url), indent=2))


if __name__ == "__main__":
    main()
