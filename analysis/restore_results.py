"""Restore the trusted TabPruner CSV release archive to a new SQLite database."""

import argparse
import csv
from contextlib import closing
import io
from pathlib import Path
import sqlite3
import zipfile


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def restore(archive: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing analysis database.
    with destination.open("xb"):
        pass
    try:
        with zipfile.ZipFile(archive) as source, closing(sqlite3.connect(destination)) as db, db:
            # The schema is trusted release content, not arbitrary external SQL.
            db.executescript(source.read("schema.sql").decode("utf-8"))
            with source.open("manifest.csv") as raw:
                manifest = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")))
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )}
            if {Path(row["file"]).stem for row in manifest} != tables:
                raise ValueError("Manifest and schema tables do not match")
            for row in manifest:
                filename = row["file"]
                table = Path(filename).stem
                columns = [r[1] for r in db.execute(f"PRAGMA table_info({quote(table)})")]
                with source.open(filename) as raw:
                    records = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
                    if next(records) != columns or len(columns) != int(row["columns"]):
                        raise ValueError(f"Column mismatch: {filename}")
                    query = f"INSERT INTO {quote(table)} VALUES ({','.join('?' for _ in columns)})"
                    count = 0
                    batch = []
                    for record in records:
                        if len(record) != len(columns):
                            raise ValueError(f"Invalid row in {filename}")
                        batch.append(tuple(None if value == r"\N" else value for value in record))
                        count += 1
                        if len(batch) == 10_000:
                            db.executemany(query, batch)
                            batch.clear()
                    if batch:
                        db.executemany(query, batch)
                    if count != int(row["rows"]):
                        raise ValueError(f"Row count mismatch: {filename}")
                    print(f"{table}: {count:,} rows")
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("SQLite integrity check failed")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    restore(args.archive, args.destination)


if __name__ == "__main__":
    main()
