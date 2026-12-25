"""Short-lived native picker. Tk must live on this process's main thread."""
from __future__ import annotations

import json
import sys


def select(options: dict) -> list[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        root.update()
        common = {"parent": root}
        if options.get("initial_dir"):
            common["initialdir"] = options["initial_dir"]
        if options["kind"] == "file":
            common.update(title="Select input file(s)",
                          filetypes=[("Clip Studio or Photoshop file", "*.clip *.psd *.psb"), ("All files", "*.*")])
            if options.get("multiple"):
                selected = filedialog.askopenfilenames(**common)
                return [str(path) for path in selected]
            selected = filedialog.askopenfilename(**common)
        else:
            selected = filedialog.askdirectory(
                title="Select input folder" if options["target"] == "input" else "Select output folder",
                mustexist=options["target"] == "input", **common,
            )
        return [str(selected)] if selected else []
    finally:
        root.destroy()


def main() -> None:
    try:
        paths = select(json.loads(sys.argv[1]))
        result = {"paths": paths}
    except ImportError as exc:
        result = {"unavailable": True, "error": str(exc)}
    except Exception as exc:
        result = {"error": str(exc)}
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
