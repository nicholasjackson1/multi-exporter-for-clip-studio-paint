from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.discovery import build_file_tasks, discover_clip_files
from clip_converter.models import FileTask


class DiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discover_single_file(self) -> None:
        clip = self.root / "a.clip"
        clip.write_bytes(b"x")
        files = discover_clip_files(clip)
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0], clip.resolve())

    def test_single_file_rejects_output_file_path(self) -> None:
        clip = self.root / "a.clip"
        clip.write_bytes(b"x")
        output_file = self.root / "result.psd"

        with self.assertRaises(ValueError) as ctx:
            build_file_tasks(clip, output_file, recursive=True, mirror_tree=True)

        self.assertIn("Output path must be a folder", str(ctx.exception))

    def test_recursive_mirror_mapping(self) -> None:
        src = self.root / "src"
        out = self.root / "out"
        (src / "nested").mkdir(parents=True)
        (src / "nested" / "a.clip").write_bytes(b"a")
        (src / "b.clip").write_bytes(b"b")

        tasks, _ = build_file_tasks(src, out, recursive=True, mirror_tree=True)
        outputs = sorted(Path(t.output_base_path).as_posix() for t in tasks)
        self.assertTrue(any(path.endswith("/out/b") for path in outputs))
        self.assertTrue(any(path.endswith("/out/nested/a") for path in outputs))

    def test_collision_safe_when_no_mirror(self) -> None:
        src = self.root / "src"
        out = self.root / "out"
        (src / "x").mkdir(parents=True)
        (src / "y").mkdir(parents=True)
        (src / "x" / "same.clip").write_bytes(b"1")
        (src / "y" / "same.clip").write_bytes(b"2")

        tasks, _ = build_file_tasks(src, out, recursive=True, mirror_tree=False)
        names = sorted(Path(t.output_base_path).name for t in tasks)
        self.assertEqual(names[0], "same")
        self.assertTrue(names[1].startswith("same__"))

    def test_flat_psd_output_uses_suffix_naming(self) -> None:
        task = FileTask(input_path=str(self.root / "a.clip"), output_base_path=str(self.root / "out" / "a"))
        self.assertTrue(str(task.output_path_for("flat_psd")).endswith("a_flat.psd"))

    def test_output_names_preserve_multi_dot_stems(self) -> None:
        task = FileTask(
            input_path=str(self.root / "drawing.final.clip"),
            output_base_path=str(self.root / "out" / "drawing.final"),
        )
        self.assertEqual(task.output_path_for("jpeg"), self.root / "out" / "drawing.final.jpeg")
        self.assertEqual(task.output_path_for("flat_psd"), self.root / "out" / "drawing.final_flat.psd")

    def test_explicit_files_survive_commonpath_failure_across_drives(self) -> None:
        file_a = self.root / "a" / "first.clip"
        file_b = self.root / "b" / "second.clip"
        file_a.parent.mkdir()
        file_b.parent.mkdir()
        file_a.write_bytes(b"a")
        file_b.write_bytes(b"b")

        original_relative_to = Path.relative_to

        def relative_to_with_drive_boundary(path, other, *args, **kwargs):
            if path == file_b.resolve() and other == Path(file_a.anchor).resolve():
                raise ValueError("different drives")
            return original_relative_to(path, other, *args, **kwargs)

        with patch("clip_converter.discovery.os.path.commonpath", side_effect=ValueError("different drives")), patch.object(
            Path, "relative_to", new=relative_to_with_drive_boundary
        ):
            tasks, _ = build_file_tasks(
                self.root,
                self.root / "out",
                mirror_tree=True,
                explicit_files=[file_a, file_b],
            )

        self.assertEqual(len(tasks), 2)
        self.assertEqual(len({task.output_base_path for task in tasks}), 2)

    def test_allow_output_inside_input_tree_and_skip_output_clips(self) -> None:
        src = self.root / "src"
        out = src / "exports"
        out.mkdir(parents=True)
        (src / "a.clip").write_bytes(b"a")
        (out / "already.clip").write_bytes(b"skip")

        tasks, _ = build_file_tasks(src, out, recursive=True, mirror_tree=True)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(Path(tasks[0].input_path), (src / "a.clip").resolve())
        self.assertTrue(Path(tasks[0].output_base_path).as_posix().endswith("/src/exports/a"))

    def test_explicit_files_build_expected_tasks(self) -> None:
        out = self.root / "out"
        (self.root / "x").mkdir(parents=True)
        (self.root / "y").mkdir(parents=True)
        file_a = self.root / "x" / "a.clip"
        file_b = self.root / "y" / "b.clip"
        file_a.write_bytes(b"a")
        file_b.write_bytes(b"b")

        tasks, source_root = build_file_tasks(
            self.root,
            out,
            recursive=True,
            mirror_tree=True,
            explicit_files=[file_a, file_b],
        )

        self.assertEqual(len(tasks), 2)
        self.assertEqual(source_root, self.root.resolve())
        outputs = sorted(Path(task.output_base_path).as_posix() for task in tasks)
        self.assertTrue(any(path.endswith("/out/x/a") for path in outputs))
        self.assertTrue(any(path.endswith("/out/y/b") for path in outputs))

    def test_repeated_explicit_source_is_only_scheduled_once(self):
        source = self.root / "a.clip"
        source.write_bytes(b"controlled")
        tasks, _ = build_file_tasks(self.root, self.root / "out",
                                    explicit_files=[source, source.parent / "." / source.name, source])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(Path(tasks[0].input_path), source.resolve())


class ExportsInSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def make(self, *names):
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return [self.root / name for name in names]

    def bases(self, entries, **kwargs):
        tasks, _ = build_file_tasks(entries[0], Path("unused"), explicit_files=entries if len(entries) > 1 else None,
                                    exports_in_source=True, **kwargs)
        return [Path(task.output_base_path).relative_to(self.root).as_posix() for task in tasks]

    def test_files_go_beside_themselves(self):
        self.assertEqual(self.bases(self.make("x/a.clip", "y/b.clip")), ["x/Exports/a", "y/Exports/b"])
        self.assertEqual(self.bases([self.root / "x/a.clip"]), ["x/Exports/a"])

    def test_folder_keeps_its_tree_and_skips_earlier_exports(self):
        self.make("art/a.clip", "art/sub/b.clip", "art/photo.psd", "art/Exports/photo_flat.psd",
                  "art/sub/Exports/other.psd", "art/Exports/copy.clip")
        self.assertEqual(self.bases([self.root / "art"]), ["art/Exports/a", "art/Exports/photo", "art/Exports/sub/b"])
        self.assertEqual(self.bases([self.root / "art"], recursive=False), ["art/Exports/a", "art/Exports/photo"])

    def test_folders_and_files_together(self):
        self.make("art/a.clip", "loose/b.clip")
        entries = [self.root / "art", self.root / "loose/b.clip", self.root / "art/a.clip"]
        self.assertEqual(self.bases(entries), ["art/Exports/a", "loose/Exports/b"])

    def test_retried_file_keeps_its_place(self):
        self.make("art/sub/b.clip", "art/a.clip")
        entries = [self.root / "art/sub/b.clip"]
        self.assertEqual(self.bases(entries, source_folders=[str(self.root / "art")]), ["art/Exports/sub/b"])
        tasks, _ = build_file_tasks(entries[0].parent, self.root / "out", explicit_files=entries,
                                    source_folders=[str(self.root / "art")])
        self.assertEqual(Path(tasks[0].output_base_path), self.root / "out/sub/b")

    def test_several_folders_with_a_chosen_output(self):
        self.make("one/a.clip", "two/a.clip")
        tasks, _ = build_file_tasks(self.root / "one", self.root / "out",
                                    explicit_files=[self.root / "one", self.root / "two"])
        self.assertEqual([Path(task.output_base_path).relative_to(self.root).as_posix() for task in tasks],
                         ["out/one/a", "out/two/a"])


if __name__ == "__main__":
    unittest.main()
