from __future__ import annotations

import io
import json
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import web_app
from clip_converter.thumbnails import clip_canvas_preview, psd_resource_thumbnail, thumbnail_png


def _png(color, size=(300, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def write_clip_with_preview(path: Path, preview: bytes) -> None:
    db = sqlite3.connect(":memory:")
    db.execute("create table CanvasPreview(ImageData BLOB)")
    db.execute("insert into CanvasPreview values (?)", (preview,))
    db.commit()
    sqlite_bytes = db.serialize()
    db.close()

    def chunk(name: bytes, body: bytes) -> bytes:
        return b"CHNK" + name + b"\0\0\0\0" + struct.pack(">I", len(body)) + body

    big_external = b"\0" * 2_000_000  # skipped by seeking, never read
    path.write_bytes(b"CSFCHUNK" + b"\0" * 16 + chunk(b"Exta", big_external) + chunk(b"SQLi", sqlite_bytes))


def write_psd_with_thumbnail(path: Path, thumb_color) -> None:
    from psd_tools import PSDImage
    from psd_tools.psd.image_resources import ImageResource

    document = PSDImage.frompil(Image.new("RGB", (400, 300), (10, 10, 10)))
    jpeg = io.BytesIO()
    Image.new("RGB", (160, 120), thumb_color).save(jpeg, format="JPEG", quality=95)
    data = struct.pack(">IIIIIIHH", 1, 160, 120, 480, 57600, len(jpeg.getvalue()), 24, 1) + jpeg.getvalue()
    document._record.image_resources[1036] = ImageResource(key=1036, data=data)
    document.save(str(path))


class ThumbnailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_clip_preview_read_by_seeking(self) -> None:
        clip = self.root / "art.clip"
        preview = _png((200, 30, 30))
        write_clip_with_preview(clip, preview)
        self.assertEqual(clip_canvas_preview(clip), preview)
        thumb = Image.open(io.BytesIO(thumbnail_png(clip, 64)))
        self.assertEqual(thumb.size, (64, 43))
        self.assertEqual(thumb.convert("RGB").getpixel((30, 20)), (200, 30, 30))

    def test_psd_resource_thumbnail_and_merged_fallback(self) -> None:
        psd = self.root / "photo.psd"
        write_psd_with_thumbnail(psd, (20, 200, 40))
        image = psd_resource_thumbnail(psd)
        self.assertEqual(image.size, (160, 120))
        self.assertTrue(np.allclose(image.getpixel((80, 60)), (20, 200, 40), atol=6))
        from psd_tools import PSDImage
        plain = self.root / "plain.psd"
        PSDImage.frompil(Image.new("RGB", (400, 300), (90, 60, 30))).save(str(plain))
        thumb = Image.open(io.BytesIO(thumbnail_png(plain, 100)))
        self.assertEqual(thumb.size, (100, 75))

    def test_output_image_thumbnail(self) -> None:
        jpeg = self.root / "out.jpeg"
        Image.new("RGB", (2000, 1000), (1, 2, 250)).save(jpeg, quality=90)
        self.assertEqual(Image.open(io.BytesIO(thumbnail_png(jpeg, 9999))).size, (512, 256))


class ThumbnailApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.saved = (web_app.DEFAULT_LOG_DIR, web_app.preset_store)
        web_app.DEFAULT_LOG_DIR = self.root / "logs"
        web_app.preset_store = web_app.PresetStore(self.root / "presets.json")
        self.client = web_app.create_app().test_client()
        self.input = self.root / "in"
        self.input.mkdir()
        self.clip = self.input / "art.clip"
        write_clip_with_preview(self.clip, _png((10, 120, 220)))

    def tearDown(self) -> None:
        web_app.DEFAULT_LOG_DIR, web_app.preset_store = self.saved
        self.tmp.cleanup()

    def test_inputs_need_a_review_first(self) -> None:
        url = "/api/thumbnail"
        self.assertEqual(self.client.get(url, query_string={"path": str(self.clip)}).status_code, 403)
        review = self.client.post("/api/jobs/preflight", json={
            "input_path": str(self.input), "output_path": str(self.root / "out"), "formats": ["png"]})
        self.assertEqual(review.status_code, 200)
        ok = self.client.get(url, query_string={"path": str(self.clip), "size": "48"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.mimetype, "image/png")
        self.assertEqual(Image.open(io.BytesIO(ok.data)).size, (48, 32))

    def test_job_outputs_are_allowed_and_everything_else_refused(self) -> None:
        job_dir = self.root / "logs" / "job-thumb"
        job_dir.mkdir(parents=True)
        out = self.root / "out"
        out.mkdir()
        Image.new("RGB", (300, 300), (5, 5, 5)).save(out / "art.png")
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": "job-thumb", "status": "completed",
            "request": {"input_path": str(self.input), "output_path": str(out)}}), encoding="utf-8")
        query = {"path": str(out / "art.png"), "job_id": "job-thumb"}
        self.assertEqual(self.client.get("/api/thumbnail", query_string=query).status_code, 200)
        outside = self.root / "elsewhere.png"
        Image.new("RGB", (10, 10)).save(outside)
        self.assertEqual(self.client.get("/api/thumbnail", query_string={**query, "path": str(outside)}).status_code, 403)
        notes = out / "notes.txt"
        notes.write_text("x")
        self.assertEqual(self.client.get("/api/thumbnail", query_string={**query, "path": str(notes)}).status_code, 415)
        self.assertEqual(self.client.get("/api/thumbnail", query_string={**query, "path": str(out / "gone.png")}).status_code, 404)
        self.assertEqual(self.client.get("/api/thumbnail", query_string={**query, "job_id": "../x"}).status_code, 400)
        self.assertEqual(self.client.get("/api/thumbnail", query_string={**query, "size": "big"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
