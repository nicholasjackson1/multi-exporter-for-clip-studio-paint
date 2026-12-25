from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
VENDOR_SCRIPT = PROJECT_DIR / "vendor" / "clip_to_psd" / "clip_to_psd.py"


class VendorConverterTests(unittest.TestCase):
    def test_converter_reads_clip_container_through_mapped_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sqlite_path = root / "source.sqlite"
            connection = sqlite3.connect(sqlite_path)
            try:
                connection.executescript(
                    """
                    CREATE TABLE Canvas(CanvasRootFolder INTEGER, CanvasUnit INTEGER, CanvasWidth REAL,
                        CanvasHeight REAL, CanvasResolution REAL);
                    INSERT INTO Canvas VALUES (1, 1, 10, 10, 300);
                    CREATE TABLE CanvasPreview(ImageData BLOB);
                    CREATE TABLE Layer(MainId INTEGER);
                    CREATE TABLE Offscreen(MainId INTEGER, LayerId INTEGER, BlockData BLOB, Attribute BLOB);
                    CREATE TABLE Mipmap(MainId INTEGER, BaseMipmapInfo INTEGER);
                    CREATE TABLE MipmapInfo(MainId INTEGER, Offscreen INTEGER);
                    """
                )
            finally:
                connection.close()

            embedded_sqlite = sqlite_path.read_bytes()
            clip_path = root / "minimal.clip"
            clip_path.write_bytes(
                b"CSFCHUNK" + (b"\x00" * 16)
                + b"CHNK" + b"SQLi" + (b"\x00" * 4)
                + len(embedded_sqlite).to_bytes(4, "big") + embedded_sqlite
            )
            extracted_sqlite = root / "extracted.sqlite"

            result = subprocess.run(
                [sys.executable, str(VENDOR_SCRIPT), str(clip_path), "--sqlite-file", str(extracted_sqlite)],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            connection = sqlite3.connect(extracted_sqlite)
            try:
                self.assertEqual(connection.execute("SELECT CanvasResolution FROM Canvas").fetchone()[0], 300)
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
