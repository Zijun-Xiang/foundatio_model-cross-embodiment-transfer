"""Freeze and import a CAD assembly without inferring collision or load safety."""
from pathlib import Path
import hashlib
import json
import numpy as np
from official_robot import quat


def freeze(root, source_root=None, output_dir='cad/camera_stand/out'):
    source_root = (source_root or root).resolve()
    source = source_root / output_dir / 'assembly_manifest.json'
    manifest_bytes = source.read_bytes()
    manifest = json.loads(manifest_bytes)
    handoff_path = source_root/'review/claude_handoff.json'
    handoff_data = json.loads(handoff_path.read_text(encoding='utf-8'))
    declared = {}
    def collect_hashes(entries):
        for key, value in entries.items():
            if isinstance(value, dict):
                collect_hashes(value)
            elif isinstance(value, str):
                declared[key] = value
    collect_hashes(handoff_data.get('file_sha256', {}))
    manifest_key = output_dir + '/assembly_manifest.json'
    if declared.get(manifest_key) != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError('Assembly does not match a complete CAD handoff; do not freeze in-progress outputs')
    if manifest['units'] != 'mm':
        raise ValueError('Only explicitly millimetre CAD manifests are supported')
    if not manifest['pose_convention'].startswith('solid = rotate(part, global X, rx)'):
        raise ValueError('Unknown CAD rotation convention')
    if manifest['instance_count'] != len(manifest['instances']):
        raise ValueError('Incomplete assembly manifest')
    tag = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    dest = root / 'simulation/cad_snapshot' / tag
    files = {source}
    for entry in manifest['instances']:
        p = (source_root / entry['stl']).resolve()
        if not p.is_relative_to((source_root/output_dir).resolve()):
            raise ValueError(f'Unexpected mesh outside CAD output: {p}')
        files.add(p)
    files.update(source_root/p for p in ['cad/design_parameters.json', 'cad/detail_parameters.json'])
    files.update(source_root/output_dir/p for p in ['parts_manifest.json','interference_report.json','mesh_report.json','bom.json','assembly_sequence.json'])
    if output_dir == 'cad/camera_stand/out':
        files.update(source_root/p for p in ['cad/camera_stand/stand_parameters.json','cad/camera_stand/build_camera_stand.py','cad/build_cad.py'])
    bom=json.loads((source_root/output_dir/'bom.json').read_text(encoding='utf-8'))
    for part in bom['parts']:
        for key in ['stl','step']:
            p=(source_root/part[key]).resolve()
            if not p.is_relative_to((source_root/output_dir).resolve()):
                raise ValueError('BOM manufacturing file outside CAD output')
            files.add(p)
    files.update(source_root/p for p in ['review/claude_handoff.json'] if (source_root/p).is_file())
    hashes = {}
    contents = {}
    for p in sorted(files):
        raw = p.read_bytes()
        relative = p.relative_to(source_root).as_posix()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        contents[relative] = raw
        if relative in declared and hashes[relative] != declared[relative]:
            raise ValueError(f'CAD dependency does not match handoff: {relative}')
    for relative, expected in hashes.items():
        if hashlib.sha256((source_root/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('CAD changed while being snapshotted; retry after handoff')
    if (dest/'snapshot.json').exists():
        previous = json.loads((dest/'snapshot.json').read_text(encoding='utf-8'))
        if previous['files_sha256'] != hashes:
            raise ValueError('Refusing to overwrite a frozen snapshot with changed dependencies')
    for relative, raw in contents.items():
        target = dest / relative
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f'Refusing to overwrite changed frozen file: {relative}')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): target.write_bytes(raw)
    record = {'path':str(dest.relative_to(root)).replace('\\','/'),
              'files_sha256':hashes, 'generated_at':manifest['generated_at'],
              'source_root':str(source_root), 'output_dir':output_dir,
              'status':'Frozen CAD candidate; independent assembly review pending; not print approved'}
    record.update(source_round=handoff_data.get('round'),source_commit=handoff_data.get('git_commit'))
    (dest/'snapshot.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    (dest.parent/'active.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def load(root):
    record = json.loads((root/'simulation/cad_snapshot/active.json').read_text(encoding='utf-8'))
    base = root / record['path']
    for relative, expected in record['files_sha256'].items():
        if hashlib.sha256((base/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen CAD hash mismatch: {relative}')
    output_dir=record.get('output_dir','cad/out')
    config='cad/camera_stand/stand_parameters.json' if output_dir=='cad/camera_stand/out' else 'cad/design_parameters.json'
    return record, base, json.loads((base/output_dir/'assembly_manifest.json').read_text(encoding='utf-8')), json.loads((base/config).read_text(encoding='utf-8'))


def add(el, world, asset, assets, base, manifest):
    records = []
    skipped = []
    for entry in manifest['instances']:
        name = entry['instance']
        if name.startswith('base_link_envelope_') or name=='desk_nominal_reference':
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
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-root',type=Path,help='Complete frozen review snapshot, or default to live repository after handoff')
    parser.add_argument('--output-dir',default='cad/camera_stand/out')
    args=parser.parse_args()
    record=freeze(Path(__file__).resolve().parents[1],args.source_root,args.output_dir)
    print(json.dumps({k:v for k,v in record.items() if k!='files_sha256'},indent=2))
    print(f"Verified {len(record['files_sha256'])} frozen dependencies")
