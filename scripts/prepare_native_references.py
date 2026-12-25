"""Copy only hash-verified generated seeds; never discover or open artwork."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


CASES = ('small_flat', 'transparency', 'medium_flat', 'masks_clipping',
         'blend_opacity', 'profile_dpi', 'groups_adjustment')


def prepare(source: Path, destination: Path):
    from psd_tools import PSDImage
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('origin') != 'generated_psd_components_only':
        raise ValueError('Only explicitly generated seeds may be prepared')
    rows = {row['id']: row for row in manifest['fixtures']}
    checked = []
    for name in CASES:
        path = source / (name + '.psd')
        if hashlib.sha256(path.read_bytes()).hexdigest() != rows[name]['sha256']:
            raise ValueError('Seed hash mismatch: ' + name)
        document = PSDImage.open(path)
        layers = list(document.descendants())
        checked.append({**rows[name], 'seed': 'seeds/' + path.name,
                        'dimensions': list(document.size),
                        'layer_kinds': [layer.kind for layer in layers],
                        'mask_count': sum(layer.has_mask() for layer in layers),
                        'out_of_canvas': any(layer.left < 0 or layer.top < 0 or
                                             layer.right > document.width or layer.bottom > document.height
                                             for layer in layers)})
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'seeds').mkdir()
    (destination / 'clips').mkdir()
    (destination / 'native').mkdir()
    for name in CASES:
        shutil.copyfile(source / (name + '.psd'), destination / 'seeds' / (name + '.psd'))
        (destination / 'native' / name).mkdir()
    (destination / 'manifest.json').write_text(json.dumps({
        'origin': 'generated_psd_components_only', 'fixtures': checked,
        'native_capture_status': 'awaiting_guided_CSP_session',
        'reference_authority': 'CSP document saved as genuine .clip and native exports; seed is not native truth',
        'unverified': ['CSP seed import', 'genuine_clip_ingestion', 'all native fidelity', 'real_artwork_acceptance']
    }, indent=2), encoding='utf-8')
    print(destination.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
