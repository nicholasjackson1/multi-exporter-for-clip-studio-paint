import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from clip_converter.native_picker import select


class NativePickerTests(unittest.TestCase):
    def test_native_modes_and_root_cleanup(self):
        root = MagicMock()
        dialogs = types.SimpleNamespace(
            askopenfilename=MagicMock(return_value="C:/controlled/a.clip"),
            askopenfilenames=MagicMock(return_value=("C:/controlled/a.clip", "C:/controlled/b.clip")),
            askdirectory=MagicMock(return_value="C:/controlled"),
        )
        module = types.SimpleNamespace(Tk=MagicMock(return_value=root), filedialog=dialogs)
        with patch.dict(sys.modules, {"tkinter": module, "tkinter.filedialog": dialogs}):
            self.assertEqual(select({"target": "input", "kind": "file", "multiple": True}),
                             ["C:/controlled/a.clip", "C:/controlled/b.clip"])
            self.assertEqual(select({"target": "input", "kind": "file"}), ["C:/controlled/a.clip"])
            select({"target": "input", "kind": "folder", "initial_dir": "C:/controlled"})
            self.assertTrue(dialogs.askdirectory.call_args.kwargs["mustexist"])
            self.assertEqual(dialogs.askdirectory.call_args.kwargs["initialdir"], "C:/controlled")
            select({"target": "output", "kind": "folder"})
            self.assertFalse(dialogs.askdirectory.call_args.kwargs["mustexist"])
            dialogs.askdirectory.side_effect = RuntimeError("controlled failure")
            with self.assertRaisesRegex(RuntimeError, "controlled failure"):
                select({"target": "output", "kind": "folder"})
        self.assertEqual(root.destroy.call_count, 5)
