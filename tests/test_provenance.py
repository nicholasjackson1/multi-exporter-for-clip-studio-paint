import json
from pathlib import Path
import tempfile
import threading
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter import provenance
from clip_converter.engine_upstream import ConversionCanceledError


class ProvenanceTests(unittest.TestCase):
    def test_reuse_requires_matching_source_settings_converter_and_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source, vendor, output = [Path(folder) / name for name in ('a.clip', 'vendor.py', 'a.psd')]
            for path in (source, vendor, output):
                path.write_bytes(b'fixture')
            event = threading.Event()
            identity = provenance.conversion_identity(source, vendor, False, event)
            self.assertFalse(provenance.verified(output, identity, event))
            provenance.record(output, identity, event)
            self.assertTrue(provenance.verified(output, identity, event))
            for path in (source, vendor):
                path.write_bytes(b'changed')
                self.assertFalse(provenance.verified(output, provenance.conversion_identity(source, vendor, False, event), event))
                path.write_bytes(b'fixture')
            self.assertFalse(provenance.verified(output, provenance.conversion_identity(source, vendor, True, event), event))
            output.write_bytes(b'changed')
            self.assertFalse(provenance.verified(output, identity, event))
            for raw in (b'null', b'[]', b'{}', b'garbage', b'x' * 16385):
                provenance.metadata_path(output).write_bytes(raw)
                self.assertFalse(provenance.verified(output, identity, event))

    def test_fingerprinting_observes_cancellation(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'fixture'
            source.write_bytes(b'data')
            event = threading.Event()
            event.set()
            with self.assertRaises(ConversionCanceledError):
                provenance.fingerprint(source, event)


if __name__ == '__main__':
    unittest.main()
