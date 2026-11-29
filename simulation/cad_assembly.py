"""Freeze and import a CAD assembly without inferring collision or load safety."""
from pathlib import Path
import hashlib
import json
import math
import shutil
import numpy as np
from official_robot import quat


def freeze(root):
    source = root / 'cad/out/assembly_manifest.json'
    manifest_bytes = source.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['units'] != 'mm':
        raise ValueError('Only explicitly millimetre CAD manifests are supported')
    if not manifest['pose_convention'].startswith('solid = rotate(part, global X, rx)'):
        raise ValueError('Unknown CAD rotation convention')
    if manifest['instance_count'] != len(manifest['instances']):
        raise ValueError('Incomplete assembly manifest')
    tag = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    dest = root / 'simulation/cad_snapshot' / tag
    dest.mkdir(parents=True, exist_ok=True)
    files = {source}
    for entry in manifest['instances']:
        p = (root / entry['stl']).resolve()
        if not p.is_relative_to((root/'cad/out').resolve()):
            raise ValueError(f'Unexpected mesh outside CAD output: {p}')
        files.add(p)
    files.update(root/p for p in ['cad/design_parameters.json', 'cad/detail_parameters.json',
                                 'cad/out/parts_manifest.json', 'cad/out/interference_report.json',
                                 'cad/out/mesh_report.json'])
    hashes = {}
    for p in sorted(files):
        raw = p.read_bytes()
        relative = p.relative_to(root).as_posix()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    for relative, expected in hashes.items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('CAD changed while being snapshotted; retry after handoff')
    record = {'path':str(dest.relative_to(root)).replace('\\','/'),
              'files_sha256':hashes, 'generated_at':manifest['generated_at'],
              'status':'Frozen CAD geometry; author checks only, independent assembly review pending'}
    (dest/'snapshot.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    (dest.parent/'active.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def load(root):
    record = json.loads((root/'simulation/cad_snapshot/active.json').read_text())
    base = root / record['path']
    for relative, expected in record['files_sha256'].items():
        if hashlib.sha256((base/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen CAD hash mismatch: {relative}')
    return record, base, json.loads((base/'cad/out/assembly_manifest.json').read_text()), json.loads((base/'cad/design_parameters.json').read_text())


def add(el, world, asset, assets, base, manifest):
    records = []
    skipped = []
    for entry in manifest['instances']:
        name = entry['instance']
        if name.startswith('base_link_envelope_'):
            skipped.append(name)  # Actual official robot link meshes replace it.
            continue
        file = base / entry['stl']
        meshname = 'cad_' + entry['part']
        dest = assets / (meshname + '.stl')
        raw = file.read_bytes()
        if not dest.exists() or dest.read_bytes() != raw:
            dest.write_bytes(raw)
        if not any(x.get('name') == meshname for x in asset.findall('mesh')):
            el(asset,'mesh',name=meshname,file=dest.name,scale=[.001]*3)
        pos = np.asarray(entry['translation_mm'],float)*.001
        rotation = quat(np.radians(entry['rotation_deg_xyz']))
        rgba = entry['color_rgba'][:]
        if entry['part'] == 'camera_envelope_nominal':
            rgba = [.10,.13,.17,1]
        el(world,'geom',name='cad_'+name,type='mesh',mesh=meshname,pos=pos,
           quat=rotation,rgba=rgba,contype=0,conaffinity=0,group=1)
        records.append({'instance':name,'part':entry['part'],'pos_m':pos.tolist(),
                        'quat_wxyz':rotation,'source_sha256':hashlib.sha256(raw).hexdigest(),
                        'collision':'visual only','cad_status':entry['status'],
                        'is_print_part':entry['printed']})
    return records, skipped


if __name__ == '__main__':
    print(json.dumps(freeze(Path(__file__).resolve().parents[1]),indent=2))
