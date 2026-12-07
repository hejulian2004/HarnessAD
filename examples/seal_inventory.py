import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
from PIL import Image

from harnessad.core.common import read_json, sha, write_json
from harnessad.core.data import load_manifest, pixel_hash

def main():
    parser = argparse.ArgumentParser(description='Compute file and pixel identities for an image inventory.')
    parser.add_argument('selected_rows', type=Path, help='JSON array of author-selected rows')
    parser.add_argument('output', type=Path, help='New version-1 manifest file')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file')
    source = args.selected_rows.resolve()
    target = args.output.resolve()
    rows = deepcopy(read_json(source))
    for row in rows:
        for view in [row, *row.get('views', [])]:
            image = (source.parent / view['image']).resolve(strict=True)
            with Image.open(image) as rgb:
                view['pixel_sha256'] = pixel_hash(np.array(rgb.convert('RGB')))
            view.update(image=os.path.relpath(image, target.parent), sha256=sha(image))
            if view.get('mask'):
                mask = (source.parent / view['mask']).resolve(strict=True)
                view.update(mask=os.path.relpath(mask, target.parent), mask_sha256=sha(mask))
    write_json(target, dict(version=1, rows=rows))
    checked = load_manifest(target)
    write_json(target, checked)

if __name__ == '__main__':
    main()
