"""Check the CSV artifact restore without depending on the large result archive."""

from pathlib import Path
import sqlite3
import tempfile
import unittest
import zipfile

from analysis.restore_results import restore


class RestoreResultsTests(unittest.TestCase):
    def test_roundtrip_preserves_null_empty_text_and_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "results.zip"
            db_path = Path(tmp) / "results.sqlite"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("schema.sql", 'CREATE TABLE results (ID INTEGER, quality REAL, note TEXT);')
                z.writestr("manifest.csv", "file,rows,columns\nresults.csv,2,3\n")
                z.writestr("results.csv", 'ID,quality,note\n1,0.5,\n2,\\N,"comma, text"\n')
            restore(archive, db_path)
            with sqlite3.connect(db_path) as connection:
                self.assertEqual(connection.execute("SELECT * FROM results ORDER BY ID").fetchall(),
                                 [(1, 0.5, ""), (2, None, "comma, text")])
            connection.close()
            with self.assertRaises(FileExistsError):
                restore(archive, db_path)

    def test_invalid_archive_leaves_no_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "results.zip"
            db_path = Path(tmp) / "results.sqlite"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("schema.sql", "CREATE TABLE results (ID INTEGER);")
                z.writestr("manifest.csv", "file,rows,columns\nresults.csv,2,1\n")
                z.writestr("results.csv", "ID\n1\n")
            with self.assertRaisesRegex(ValueError, "Row count mismatch"):
                restore(archive, db_path)
            self.assertFalse(db_path.exists())
