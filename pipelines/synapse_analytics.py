from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass


@dataclass
class SynapseQuery:
    name: str
    sql: str


def required_queries(table_fqn: str) -> list[SynapseQuery]:
    return [
        SynapseQuery(
            "fraud_rate_by_merchant",
            f"""
            SELECT ProductCD AS merchant, AVG(CAST(isFraud AS FLOAT)) AS fraud_rate, COUNT(*) AS tx_count
            FROM {table_fqn}
            GROUP BY ProductCD
            ORDER BY fraud_rate DESC;
            """,
        ),
        SynapseQuery(
            "hourly_distribution",
            f"""
            SELECT hour, AVG(CAST(isFraud AS FLOAT)) AS fraud_rate, COUNT(*) AS tx_count
            FROM {table_fqn}
            GROUP BY hour
            ORDER BY hour;
            """,
        ),
        SynapseQuery(
            "card_velocity",
            f"""
            SELECT card1, AVG(daily_tx_count_per_card) AS avg_daily_velocity, COUNT(*) AS tx_count
            FROM {table_fqn}
            GROUP BY card1
            ORDER BY avg_daily_velocity DESC;
            """,
        ),
        SynapseQuery(
            "email_domain_risk",
            f"""
            SELECT P_emaildomain, AVG(CAST(isFraud AS FLOAT)) AS fraud_rate, COUNT(*) AS tx_count
            FROM {table_fqn}
            GROUP BY P_emaildomain
            ORDER BY fraud_rate DESC;
            """,
        ),
        SynapseQuery(
            "feature_null_rates",
            f"""
            SELECT
              AVG(CASE WHEN TransactionAmt IS NULL THEN 1.0 ELSE 0.0 END) AS transactionamt_null_rate,
              AVG(CASE WHEN addr1 IS NULL THEN 1.0 ELSE 0.0 END) AS addr1_null_rate,
              AVG(CASE WHEN V1 IS NULL THEN 1.0 ELSE 0.0 END) AS v1_null_rate
            FROM {table_fqn};
            """,
        ),
    ]


def run_queries(
    connection_string: str,
    table_fqn: str,
    execute: bool = False,
) -> dict[str, str]:
    queries = required_queries(table_fqn)
    if not execute:
        return {q.name: q.sql.strip() for q in queries}

    try:
        import pyodbc  # type: ignore
    except ImportError as exc:
        raise ImportError("pyodbc is required when --execute is used.") from exc

    statuses: dict[str, str] = {}
    with pyodbc.connect(connection_string) as conn:
        with conn.cursor() as cursor:
            for query in queries:
                cursor.execute(query.sql)
                statuses[query.name] = "executed"
        conn.commit()
    return statuses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synapse analytics query utility.")
    parser.add_argument("--table-fqn", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--connection-string", default=os.environ.get("SYNAPSE_SQL_CONNECTION_STRING"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.execute and not args.connection_string:
        raise EnvironmentError("SYNAPSE_SQL_CONNECTION_STRING is required for --execute.")
    print(
        json.dumps(
            run_queries(
                connection_string=args.connection_string or "",
                table_fqn=args.table_fqn,
                execute=args.execute,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
