"""Opt-in instrumentation of vendored code without changing its source file."""
import ast
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter import fast_vendor, performance as perf

FUNCTIONS = {"extract_csp": "source_conversion", "get_sql_data_layer_chunks": "sqlite_parsing",
    "decode_to_psd_rle": "layer_channel_generation", "rle_compress": "rle_compression",
    "join_rle_scanlines_to_psd_channel": "channel_buffer_assembly", "export_canvas_preview": "canvas_preview",
    "write_layers_data_section": "layer_section_serialization", "export_psd": "intermediate_serialization",
    "get_layers_bitmaps": "layer_mapping", "save_psd": "photoshop_generation"}


def write(handle, *args, **kwargs):
    name = "memory_serialization_write" if isinstance(handle, io.BytesIO) else "intermediate_disk_write"
    return perf.call(name, handle.write, *args, **kwargs)


class Instrument(ast.NodeTransformer):
    def __init__(self):
        self.function = None

    def visit_FunctionDef(self, node):
        previous, self.function = self.function, node.name
        self.generic_visit(node)
        self.function = previous
        if node.name in FUNCTIONS:
            decorator = ast.Call(func=ast.Name(id="_profile_timed", ctx=ast.Load()),
                args=[ast.Constant(FUNCTIONS[node.name])], keywords=[])
            node.decorator_list.insert(0, decorator)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "write":
                wrapped = ast.Call(func=ast.Name(id="_profile_write", ctx=ast.Load()),
                    args=[node.func.value] + node.args, keywords=node.keywords)
                if self.function == "extract_csp":
                    wrapped = ast.Call(func=ast.Name(id="_profile_call", ctx=ast.Load()),
                        args=[ast.Constant("sqlite_extraction_write"), ast.Name(id="_profile_write", ctx=ast.Load()),
                              node.func.value] + node.args, keywords=node.keywords)
                return ast.copy_location(wrapped, node)
            name = None
            if node.func.attr == "decompress" and isinstance(node.func.value, ast.Name) and node.func.value.id == "zlib":
                name = "layer_mask_block_decompression"
            elif node.func.attr == "read" and self.function == "extract_csp":
                name = "source_file_read"
            if name:
                return ast.copy_location(ast.Call(func=ast.Name(id="_profile_call", ctx=ast.Load()),
                    args=[ast.Constant(name), node.func] + node.args, keywords=node.keywords), node)
        return node


def main():
    script, destination = Path(sys.argv[1]), Path(sys.argv[2])
    sys.argv = [str(script)] + sys.argv[3:]
    recorder = perf.Recorder(destination.parent)
    tree = ast.fix_missing_locations(Instrument().visit(ast.parse(script.read_text(encoding="utf-8"))))
    namespace = {"_profile_timed": perf.timed, "_profile_call": perf.call, "_profile_write": write}
    try:
        with perf.bind(recorder):
            # Same compiled encoder as normal runs, so profiles measure what users get.
            fast_vendor.run(compile(tree, str(script), "exec"), script, namespace,
                            wrap=perf.timed(FUNCTIONS["rle_compress"]))
    finally:
        try:
            recorder.finish(destination)
        except (OSError, ValueError):
            # Optional diagnostics must not change the converter's exit outcome.
            pass


if __name__ == "__main__":
    main()
