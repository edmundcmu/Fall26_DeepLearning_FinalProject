from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from ase.io import iread, write

root = Path('outputs/H2_Cu_full_dataset')
raw = root/'h2cu.xyz'
manifest = json.loads((root/'existing_split_manifest.json').read_text())
assert sha256(raw.read_bytes()).hexdigest() == manifest['source_sha256']
original = [r for r in manifest['structures'] if r['split'] == 'test']
keys = {tuple(r['cell']) for r in original}
assert len(keys) == 1
removed = set(manifest['removed_duplicate_source_indices'])
frames = []
for i, a in enumerate(iread(raw, ':')):
    key = tuple(np.round(a.cell.array.reshape(-1), 6))
    if key in keys and i not in removed:
        a.info['source_index'] = i
        a.info['source_sha256'] = manifest['source_sha256']
        frames.append(a)
ids = [int(a.info['source_index']) for a in frames]
assert len(ids) == 1035 and len(set(ids)) == len(ids)
assert {r['source_index'] for r in original} <= set(ids)
out = Path('work/u0_full_test')
write(out/'test_full.extxyz', frames, format='extxyz')
info = {'split': 'full existing test cell family', 'frames': len(frames), 'composition': dict(Counter(a.get_chemical_formula() for a in frames)), 'includes_previously_held_out_200': True, 'source_sha256': manifest['source_sha256'], 'removed_duplicate_source_indices': sorted(removed), 'test_source_indices': ids, 'test_file_sha256': sha256((out/'test_full.extxyz').read_bytes()).hexdigest()}
(out/'test_manifest.json').write_text(json.dumps(info, indent=2)+'\n')
print({k:v for k,v in info.items() if k != 'test_source_indices'})
