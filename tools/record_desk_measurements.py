"""Record direct user measurements and preserve the preceding deliverables."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def write(path, value):
    (ROOT / path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def archive_once():
    dest = ROOT / 'simulation/history/round009_before_measured_desk'
    if not dest.exists():
        files = [ROOT / 'simulation' / n for n in ['scene.xml', 'scene_manifest.json', 'VIEWING.txt', 'cad_snapshot/active.json']]
        files.extend((ROOT / 'simulation/renders').rglob('*'))
        xml = ET.parse(ROOT / 'simulation/scene.xml')
        files.extend(ROOT / 'simulation/assets' / e.attrib['file'] for e in xml.findall('./asset/mesh'))
        for path in sorted(set(files)):
            if not path.is_file():
                continue
            target = dest / path.relative_to(ROOT / 'simulation')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        record = {'status': 'Historical Round 9 scene at provisional 600 mm depth; user later reports 800 mm',
                  'files_sha256': {p.relative_to(dest).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.rglob('*') if p.is_file()}}
        (dest / 'archive_manifest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    backup = ROOT / 'review/history/document_v06'
    if not backup.exists():
        backup.mkdir(parents=True)
        for name in ['01_Claude实施指导.docx', '02_交流与审查记录.docx', 'tools/build_guides.py', 'tools/update_layout_documents.py']:
            shutil.copy2(ROOT / name, backup / Path(name).name)
        (backup / 'sha256.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in backup.iterdir() if p.is_file()}, indent=2), encoding='utf-8')


def main():
    archive_once()
    evidence = 'references/user_measurements/desk_20261129.json'
    scope = read('configs/project_scope.json')
    scope.update(revision='2026-11-29-symmetric-stand-measured-desk', desk_thickness_measured_mm=25,
                 desk_depth_y_measured_mm=800, desk_width_x_measured_mm=None, desk_measurement_evidence=evidence,
                 handoff='review/codex_to_claude_014.md (supplements 011 and 013)')
    write('configs/project_scope.json', scope)
    measure = read('references/user_measurements/measurements.json')
    measure.update(desk_thickness_mm=25, desk_depth_y_mm=800, desk_measurement_update=evidence)
    write('references/user_measurements/measurements.json', measure)
    inventory = read('configs/hardware_inventory.json')
    inventory['workbench'].update(measured_depth_y_mm=800, measured_thickness_mm=25, measured_width_x_mm=None,
                                  measurement_source=evidence, existing_desk='User reports 800 mm front-to-back depth and 25 mm tabletop thickness')
    write('configs/hardware_inventory.json', inventory)
    progress = read('review/codex_progress.json')
    progress.update(updated_local=datetime.now().astimezone().isoformat(),
                    user_update='Desk front-to-back depth 800 mm; tabletop thickness 25 mm; X width still provisional',
                    desk_measurement_record=evidence)
    progress['future_measurements'] = [m for m in progress['future_measurements'] if m != 'desk thickness']
    for round_number, description in [
        (10, '313 independent tests passed; FR8-01/02/04 closed; FR10-01 P1 remains in deferred cleanup after enable failure. M2 not accepted.'),
        (11, 'Targeted checker review closes FR9-01; geometry unchanged from Round 9. No new physical or load validation.')]:
        path = f'review/supervisor_formal_round_{round_number:03d}.json'
        progress['supervision'][f'round{round_number}_independent_review'] = description
        progress['supervision'][f'round{round_number}_report'] = path
        progress['supervision'][f'round{round_number}_report_sha256'] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    progress['documents']['next_update'] = 'v0.7: measured 800 mm depth / 25 mm thickness, Round 10 and Round 11 formal reviews'
    progress['claude']['scope_handoff'] = '014 written with direct user desk dimensions; implementation acknowledgment pending'
    write('review/codex_progress.json', progress)
    print('Archived the 600 mm scene and v0.6 documents; recorded 800 mm Y depth and 25 mm thickness.')


if __name__ == '__main__':
    main()
