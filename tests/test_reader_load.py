"""Load the synthetic rehearsal dataset with the LOCKED vendored LeRobot reader and cross-check items, images and action chunks
against the capture trace and the segment policy (M3, round 26). Offline; imports the vendored lerobot (torch + datasets)."""
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bundle_recorder import FPS, run_rehearsal  # noqa: E402

from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset  # noqa: E402
from nexarm_transfer.reader_load import reader_load_check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_reader_load_check.py"
CHUNK = 10


@pytest.fixture(scope="module")
def stalled_dataset(tmp_path_factory):
    ds = tmp_path_factory.mktemp("reader") / "ds"
    run_rehearsal(ds, episodes=((100.0, 30), (200.0, 14)), stall={"wrist_right": (100.4, 100.8)}, train=(0,))   # 3 segments: 2 from capture 0 (one break), 1 from capture 1
    assert check_dataset(ds, ExpectedSchema(fps=FPS)).passed
    return ds


def test_locked_reader_loads_images_state_and_clamped_action_chunks(stalled_dataset):
    rep = reader_load_check(stalled_dataset, chunk=CHUNK)
    assert rep["passed"], rep["problems"]
    c, m = rep["checks"], rep["metrics"]
    assert c["reader_loads"] and c["length_matches_data_rows"] and c["episodes_match_segments"] and c["items_accessible"]
    assert c["images_decoded_pixel_exact"] and m["images_checked_pixel_exact"] == m["num_frames"] * 3
    assert c["action_chunks_within_segment"] and m["action_chunks_checked"] == m["num_frames"] and c["segment_boundary_exercised"] and m["padded_chunk_positions"] > 0
    assert m["num_episodes"] == 3 and sorted(m["camera_keys_from_reader"]) == ["observation.images.wrist_left", "observation.images.wrist_right", "observation.images.zed_left"]
    assert rep["sample_item"]["action_chunk_shape"] == [CHUNK, 12] and rep["sample_item"]["images"]["observation.images.zed_left"] == [3, 24, 32] and isinstance(rep["sample_item"]["task"], str)
    env = rep["environment"]
    assert env["lerobot_path"].replace("\\\\", "/").find("vendor/lerobot-nexarm/src/lerobot") >= 0 or "vendor" in env["lerobot_path"]
    assert env["datasets"] and env["torch"] and env["pyarrow"] and env["pillow"]


def test_reader_cli_writes_a_report_and_exits_0(stalled_dataset, tmp_path):
    out = tmp_path / "reader_report.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(stalled_dataset), "--chunk", str(CHUNK), "--out", str(out)], capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["passed"] and rep["command"].endswith(f"--chunk {CHUNK} --out {out}") and rep["metrics"]["action_chunks_checked"] == rep["metrics"]["num_frames"]
    last = json.loads(r.stdout.strip().splitlines()[-1])
    assert last["passed"] and last["metrics"]["padded_chunk_positions"] > 0


def test_action_chunk_crossing_a_break_is_detected_when_episode_metadata_is_merged(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    em = pq.read_table(ep_path).to_pydict()
    assert len(em["episode_index"]) == 2
    em["dataset_to_index"][0] = em["dataset_to_index"][1]                      # episode 0's metadata now spans the break into segment 1
    em["length"][0] = em["dataset_to_index"][1] - em["dataset_from_index"][0]
    pq.write_table(pa.table(em), ep_path)
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and not rep["checks"]["action_chunks_within_segment"]
    assert any("action_values_not_from_clamped_segment_rows" in p or "action_is_pad_mismatch" in p for p in rep["problems"]["action_chunks_within_segment"])
    assert "capture_trace_segments_consistent" in check_dataset(ds, ExpectedSchema(fps=FPS)).failures   # the dataset checker catches the same merge


def test_bare_relative_path_image_column_is_not_loadable_by_the_locked_reader(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 6),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    for key in ("observation.images.zed_left", "observation.images.wrist_left", "observation.images.wrist_right"):
        d[key] = [cell["path"] for cell in d[key]]                             # the storage mode the reviewers asked to settle: bare relative paths
    pq.write_table(pa.table(d), f0)
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and not rep["checks"]["items_accessible"] and "FileNotFoundError" in rep["problems"]["item_access"]
    assert "capture_trace_images_bound" in check_dataset(ds, ExpectedSchema(fps=FPS)).failures           # and the checker refuses it too (bytes missing)


def test_tampered_image_bytes_are_seen_by_the_reader(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 6),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    schema = pq.read_schema(f0)
    d = pq.read_table(f0).to_pydict()
    from nexarm_transfer.bundle_recorder import load_png, png_bytes
    cell = dict(d["observation.images.wrist_left"][1])
    img = load_png(ds / cell["path"]).copy()
    img[3, 3, 1] ^= 0x7F
    cell["bytes"] = png_bytes(img)                                               # embedded bytes differ from the trace's PNG
    d["observation.images.wrist_left"][1] = cell
    pq.write_table(pa.table(d, schema=schema), f0)
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and any("item1:observation.images.wrist_left:pixels_differ_from_trace_png" in p for p in rep["problems"]["images_decoded_pixel_exact"])


# ----------------------------------------------------------------------------- FR26-01 / FR26-02 at the reader stage
def test_reader_stage_refuses_an_invalid_segment_policy_and_a_segments_definition_that_hides_a_break(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    rep0 = reader_load_check(ds, chunk=CHUNK)
    assert rep0["passed"] and rep0["checks"]["segment_policy_valid"] and rep0["checks"]["segments_match_policy"] and rep0["checks"]["task_declaration_consistent"]
    ip = ds / "meta" / "info.json"
    info = json.loads(ip.read_text(encoding="utf-8"))
    info["nexarm_rehearsal"]["segmentation"]["segment_gap_tol_s"] = float("nan")
    ip.write_text(json.dumps(info), encoding="utf-8")
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and not rep["checks"]["segment_policy_valid"] and not rep["checks"]["segments_match_policy"] and any("segment_gap_tol_s_not_finite" in p for p in rep["problems"]["segment_policy_valid"])
    # valid policy but a segments definition that merges the two real segments across the 0.35 s break
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    sp = ds / "meta" / "nexarm_segments.json"
    doc = json.loads(sp.read_text(encoding="utf-8"))
    s0, s1 = doc["segments"][0], doc["segments"][1]
    doc["segments"] = [dict(s0, row_to=s1["row_to"], n_rows=s0["n_rows"] + s1["n_rows"], capture_rows=[s0["capture_rows"][0], s1["capture_rows"][1]], tick_end_s=s1["tick_end_s"])]
    sp.write_text(json.dumps(doc), encoding="utf-8")
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and not rep["checks"]["segments_match_policy"] and any("capture_episode0:derived=" in p for p in rep["problems"]["segments_match_policy"])
    assert not rep["checks"]["episodes_match_segments"]


def test_reader_stage_fails_when_the_task_table_text_disagrees_with_the_declaration(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 8),))
    import pandas as pd
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["DIFFERENT synthetic task B"], name="task")).to_parquet(ds / "meta" / "tasks.parquet")
    from nexarm_transfer.stats_record import write_stats_record
    write_stats_record(ds, [0], "train", "test_rebind", None, {})
    rep = reader_load_check(ds, chunk=CHUNK)
    assert not rep["passed"] and not rep["checks"]["task_declaration_consistent"] and not rep["checks"]["task_string"]
    assert any("task_text_disagrees_with_declaration:'DIFFERENT synthetic task B'" in p for p in rep["problems"]["task_string"])
    out = tmp_path / "rep.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(ds), "--chunk", str(CHUNK), "--out", str(out)], capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 1 and json.loads(out.read_text(encoding="utf-8"))["checks"]["task_string"] is False
