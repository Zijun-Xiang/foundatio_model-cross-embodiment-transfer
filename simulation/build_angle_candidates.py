"""Derive actual interchangeable camera mounts from the frozen CAD source.

Writes simulation-only candidates, never the frozen source or live cad/ output.
No printed-part redesign, device access or physical validation occurs here.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

from cad_assembly import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'simulation/angle_candidates'


def main():
    snapshot, base, original, cfg = load(ROOT)
    source = base/'cad/camera_stand/build_camera_stand.py'
    spec = importlib.util.spec_from_file_location('frozen_stand_for_optics', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.OUT = OUT
    module.B.OUT = OUT
    # Output is rooted in simulation; export_parts does not call the CAD main.
    module.REL = OUT.relative_to(ROOT).as_posix()
    for sub in ['stl', 'step']:
        (OUT/sub).mkdir(parents=True, exist_ok=True)
    cr = module.B.build_cradle()
    module.build_free_pads(cr)
    angles = [45, 50, 55, 60, 65, 70, 75]
    module.S['camera']['pitch_options_deg'] = angles
    blocks = {p:module.B.build_angle_block(p) for p in angles}
    module.B.build_tube('post_segment_150', module.D['post'], 'gantry', 'post', ln=cfg['column']['segment_length'])
    module.B.build_pins()
    module.B.build_cable_clip()
    module.build_desk_reference()
    cl = module.build_clamp_base()
    head = module.build_t_head()
    candidates = {}
    used = set()
    for pitch in angles:
        scene, report, _ = module.stand_scene(cr, blocks, pitch, cl, head)
        if not report['pairwise']['pass'] or not report['camera_mount_checks']['scene_pass']:
            raise RuntimeError(f'Frozen generator reported interference for {pitch} degrees')
        # Includes all pairs, even intended pad contacts skipped by the author.
        all_pairs = scene.pairwise_interference()
        if not all_pairs['pass']:
            raise RuntimeError(f'All-pair check failed for {pitch} degrees')
        used.update(i['part'] for i in scene.instances)
        candidate = {'status':'simulation-derived actual angle-block assembly, not an independently released manufacturing handoff',
                     'source_snapshot':snapshot['path'], 'source_commit':snapshot['source_commit'],
                     'source_builder_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                     'pitch_deg':pitch, 'desk':cfg['desk'], 'instances':scene.instances,
                     'all_pairs':all_pairs, 'camera_mount_scene_pass':report['camera_mount_checks']['scene_pass']}
        path = OUT/f'assembly_{pitch}deg.json'
        path.write_text(json.dumps(candidate, indent=2), encoding='utf-8')
        candidates[str(pitch)] = path.relative_to(ROOT).as_posix()
    parts = module.export_parts(used)
    if not all(p.get('exported') for p in parts.values()):
        raise RuntimeError('Part export failed')
    (OUT/'parts_manifest.json').write_text(json.dumps(parts, indent=2), encoding='utf-8')
    # The default source pose must reproduce its published transforms exactly.
    nominal = json.loads((ROOT/candidates[str(cfg['camera']['pitch_default_deg'])]).read_text(encoding='utf-8'))
    before = {i['instance']:i for i in original['instances']}
    for entry in nominal['instances']:
        for key in ['part', 'translation_mm', 'rotation_deg_xyz']:
            if before[entry['instance']][key] != entry[key]:
                raise RuntimeError('Default-pose reproduction does not match the frozen manifest')
    # All common output meshes must match the frozen manufacturing geometry.
    matched = []
    for name in parts:
        frozen = base/f'cad/camera_stand/out/stl/{name}.stl'
        current = OUT/f'stl/{name}.stl'
        if frozen.exists():
            if frozen.read_bytes() != current.read_bytes():
                raise RuntimeError(f'Common mesh changed: {name}')
            matched.append(name)
    record = {'source_snapshot':snapshot['path'], 'candidates':candidates,
              'original_pitch_options_deg':cfg['camera']['pitch_options_deg'],
              'new_simulation_only_pitch_options_deg':[p for p in angles if p not in cfg['camera']['pitch_options_deg']],
              'common_meshes_byte_identical':matched, 'default_transforms_exact':True,
              'scope':'Actual alternate angle blocks and corresponding camera/cradle transforms; all-pair static geometry checks only; no fit/load/motion approval',
              'files_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name != 'provenance.json'}}
    (OUT/'provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({'angles':angles, 'common_meshes_byte_identical':len(matched), 'output':str(OUT)}, indent=2))


if __name__ == '__main__':
    main()
