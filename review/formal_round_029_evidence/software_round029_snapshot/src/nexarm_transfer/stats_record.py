"""Statistics record for a LeRobot-v3 dataset: meta/nexarm_stats_record.json (M3; supervisor rounds 15/18/19/20).

What the record IS: a self-declared description, written by whoever produced meta/stats.json, of
  * the split name and the sorted episode set the statistics are DECLARED to cover,
  * every data file (path, sha256, rows, episodes present, rows contributing to the declared subset, contributes flag),
  * the metadata files that fix episode ranges and session grouping (meta/info.json, meta/episodes/**.parquet,
    meta/tasks.parquet, meta/nexarm_splits.json) with their sha256,
  * the sha256 of meta/stats.json itself,
  * the feature keys in order with dims / names / dtype as meta/info.json declares them,
  * the numeric conventions (population std ddof=0, float64 accumulation, no non-finite values, count = contributing rows),
  * the generator as DECLARED by the caller (name, module sha256, git commit, parameters).

What the checker (`verify_stats_record`) establishes, fail-closed, from the files that are present NOW:
  * file integrity: every listed data / metadata file exists with the recorded sha256 and no such file is unlisted,
  * inventory consistency: rows, episodes_present, rows_contributing and contributes of every data file equal the actual
    inventory for the declared subset (FR20-01),
  * key order / dims / names / dtype equal meta/info.json and the key order of meta/stats.json,
  * recomputation: mean / std / min / max recomputed over the DECLARED episode subset from the listed files equal
    meta/stats.json within tolerance, and stats.count is present and equals the actual number of contributing rows (FR20-01),
  * generator block: declared fields present and well-formed; the module hash is VERIFIED only when the declared module can be
    resolved locally (nexarm_transfer.*) and then must match; otherwise it is reported as declared-only.

What it does NOT establish (FR20-02): how meta/stats.json was historically produced. A validated record shows that the stored
statistics are consistent with the declared train subset of the bound files; another input set with identical statistics
(e.g. a held-out subset with the same values and the same row count) cannot be excluded, and the generator block is a
self-declaration. Generation history therefore stays `self_declared`; a missing record keeps provenance `unknown`.
The record is never evidence that the data are real captures.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001  pragma: no cover
    pq = None

RECORD_VERSION = 2
RECORD_REL_PATH = "meta/nexarm_stats_record.json"
STATS_REL_PATH = "meta/stats.json"
NUMERIC_CONVENTIONS = {"mean": "arithmetic mean over rows", "std": "population standard deviation (ddof=0)", "min_max": "elementwise over rows",
                       "count": "number of rows that contributed (one-element list; REQUIRED in stats.json when a record exists)", "accumulation_dtype": "float64",
                       "non_finite_policy": "not allowed (checker fails on NaN/Inf)"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
INVENTORY_FIELDS = ("rows", "episodes_present", "rows_contributing", "contributes")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(start: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=start, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _data_files(root: Path) -> list[Path]:
    return sorted((root / "data").rglob("*.parquet"))


def _metadata_files(root: Path) -> list[Path]:
    """Files that fix episode ranges, tasks and session grouping (bound for dataset-version integrity; reviewer answer round 20)."""
    out = [root / "meta" / "info.json", root / "meta" / "tasks.parquet", root / "meta" / "nexarm_splits.json",
           root / "meta" / "nexarm_capture_trace.parquet", root / "meta" / "nexarm_capture_rejections.json", root / "meta" / "nexarm_segments.json"]   # capture trace, ledger, segments when present
    out += sorted((root / "meta" / "episodes").rglob("*.parquet")) if (root / "meta" / "episodes").exists() else []
    return [p for p in out if p.exists()]


def file_inventory(root: Path, episodes: list[int], files: list[Path] | None = None) -> dict[str, Any]:
    """Per data file: rows, episodes present, rows that belong to `episodes`, contributes flag. Reads only episode_index."""
    if pq is None:  # pragma: no cover
        raise RuntimeError("pyarrow is required")
    files = files if files is not None else _data_files(root)
    ep_set = set(int(e) for e in episodes)
    per_file: dict[str, Any] = {}
    for f in files:
        t = pq.read_table(f, columns=["episode_index"])
        ei = np.asarray(t.column("episode_index").to_pylist())
        sel = np.isin(ei, np.asarray(sorted(ep_set))) if ep_set else np.zeros(len(ei), bool)
        n_c = int(sel.sum())
        per_file[f.relative_to(root).as_posix()] = {"rows": int(t.num_rows), "episodes_present": sorted(int(x) for x in set(ei.tolist())), "rows_contributing": n_c, "contributes": n_c > 0}
    return per_file


def compute_statistics(root: Path, episodes: list[int], keys: list[str], files: list[Path] | None = None) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    """Recompute mean/std(ddof=0)/min/max/count per key over the rows whose episode_index is in `episodes`, reading the given
    data files (default: every data/**.parquet). Returns (stats, per_file_inventory). Raises on non-finite values or bad shapes."""
    if pq is None:  # pragma: no cover
        raise RuntimeError("pyarrow is required")
    files = files if files is not None else _data_files(root)
    ep_set = set(int(e) for e in episodes)
    cols: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    per_file = file_inventory(root, episodes, files)
    for f in files:
        t = pq.read_table(f)
        ei = np.asarray(t.column("episode_index").to_pylist())
        sel = np.isin(ei, np.asarray(sorted(ep_set))) if ep_set else np.zeros(len(ei), bool)
        for k in keys:
            a = np.asarray(t.column(k).to_pylist(), dtype=np.float64)
            if a.ndim != 2:
                raise ValueError(f"{k}: rows are not fixed-length vectors")
            cols[k].append(a[sel])
    stats: dict[str, dict[str, list[float]]] = {}
    for k in keys:
        a = np.concatenate(cols[k], axis=0) if cols[k] else np.zeros((0, 0))
        if a.size == 0:
            raise ValueError(f"{k}: no contributing rows for episodes {sorted(ep_set)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values in the contributing rows")
        stats[k] = {"mean": a.mean(axis=0).tolist(), "std": a.std(axis=0, ddof=0).tolist(), "min": a.min(axis=0).tolist(), "max": a.max(axis=0).tolist(), "count": [int(a.shape[0])]}
    return stats, per_file


def write_stats_record(root: Path, episodes: list[int], split_name: str, generator_name: str, generator_module: Path | None, parameters: dict[str, Any],
                       keys: tuple[str, ...] = ("observation.state", "action")) -> Path:
    """Write meta/nexarm_stats_record.json describing the CURRENT files. Call AFTER stats.json, every data file and every
    metadata file are final. The writer records the file inventory and hashes and the caller's DECLARATIONS (episodes, split
    name, generator) as given; it computes no statistics. The checker decides whether the declarations are consistent with
    meta/info.json and the files; it cannot verify the history of how stats.json was made."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    feats = info.get("features", {})
    files = _data_files(root)
    per_file = file_inventory(root, episodes, files)
    record = {
        "record_version": RECORD_VERSION,
        "purpose": "self-declared description binding meta/stats.json to the declared split subset, the data and metadata files (sha256), the key order and the declared generator; nexarm_transfer.dataset_check recomputes consistency on the present files. NOT evidence of the historical generation process and NOT evidence of real-data origin",
        "split": {"name": split_name, "episodes": sorted(int(e) for e in episodes), "declared_in": "meta/info.json splits", "declared_by": "caller of write_stats_record (self-declared)"},
        "data_files": [{"path": f.relative_to(root).as_posix(), "sha256": sha256_file(f), **per_file[f.relative_to(root).as_posix()]} for f in files],
        "metadata_files": [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p)} for p in _metadata_files(root)],
        "stats_file": {"path": STATS_REL_PATH, "sha256": sha256_file(root / STATS_REL_PATH)},
        "keys": [{"key": k, "order": i, "dims": list(feats.get(k, {}).get("shape", [])), "names": list(feats.get(k, {}).get("names", []) or []), "dtype": feats.get(k, {}).get("dtype")} for i, k in enumerate(keys)],
        "numeric_conventions": dict(NUMERIC_CONVENTIONS),
        "generator": {"name": generator_name, "module_sha256": sha256_file(generator_module) if generator_module is not None and Path(generator_module).exists() else None,
                      "git_commit": _git_commit(Path(generator_module).parent if generator_module is not None else root), "parameters": parameters,
                      "status": "self_declared: the checker verifies format and, for a locally resolvable nexarm_transfer module, the module hash; it cannot verify that this generator ran"},
    }
    p = root / RECORD_REL_PATH
    p.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _resolve_module(name: str) -> Path | None:
    """Local source file for a declared generator of the form nexarm_transfer.<module>[.<callable>]; None when not resolvable."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != "nexarm_transfer":
        return None
    here = Path(__file__).resolve().parent
    for n in range(len(parts), 1, -1):
        cand = here.joinpath(*parts[1:n]).with_suffix(".py")
        if cand.exists():
            return cand
    return None


def verify_stats_record(root: Path, info: dict, stats: dict, train_episodes: set[int], keys: tuple[str, ...], tol: float) -> tuple[dict[str, bool], dict[str, Any]]:
    """Verify every binding of the record against the files present now (see module docstring for what is and is not
    established). Returns (checks, metrics); checks are empty with metrics['stats_record'] = 'absent' when there is no record."""
    root = Path(root)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    p = root / RECORD_REL_PATH
    if not p.exists():
        metrics["stats_record"] = "absent"
        return checks, metrics
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(rec, dict)
    except Exception as e:  # noqa: BLE001
        metrics["stats_record"] = f"unreadable:{type(e).__name__}"
        checks["stats_record_readable"] = False
        return checks, metrics
    metrics["stats_record"] = "present"
    metrics["stats_record_generation_history"] = "self_declared (the record cannot establish how stats.json was historically produced; another input set with identical statistics cannot be excluded)"
    checks["stats_record_readable"] = True
    checks["stats_record_version_supported"] = rec.get("record_version") == RECORD_VERSION

    # ---- declared split vs info
    split = rec.get("split") if isinstance(rec.get("split"), dict) else {}
    rec_eps = split.get("episodes") if isinstance(split.get("episodes"), list) else None
    rec_eps_set = set(int(e) for e in rec_eps) if rec_eps is not None and all(isinstance(e, int) and not isinstance(e, bool) for e in rec_eps) else None
    checks["stats_record_split_matches_info"] = split.get("name") == "train" and rec_eps_set is not None and rec_eps_set == set(train_episodes) and bool(rec_eps_set)
    metrics["stats_record_split"] = {"name": split.get("name"), "episodes": rec_eps, "info_train_episodes": sorted(train_episodes)}

    # ---- data files: existence + sha256 + nothing unlisted
    actual = {f.relative_to(root).as_posix(): f for f in _data_files(root)}
    listed = rec.get("data_files") if isinstance(rec.get("data_files"), list) else []
    file_problems: list[str] = []
    listed_paths: set[str] = set()
    entries: dict[str, dict] = {}
    seen_paths: list[str] = [ent["path"] for ent in listed if isinstance(ent, dict) and isinstance(ent.get("path"), str)]
    duplicates = sorted({pth for pth in seen_paths if seen_paths.count(pth) > 1})
    for pth in duplicates:
        file_problems.append(f"duplicate_path:{pth}")           # FR21-01: a record path must be unique; a later entry never shadows an earlier one
    for ent in listed:
        if not isinstance(ent, dict) or not isinstance(ent.get("path"), str):
            file_problems.append("malformed_entry")
            continue
        if ent["path"] in duplicates:
            continue                                            # none of the duplicate entries is accepted as the inventory of that file
        listed_paths.add(ent["path"])
        entries[ent["path"]] = ent
        f = actual.get(ent["path"])
        if f is None:
            file_problems.append(f"missing:{ent['path']}")
        elif sha256_file(f) != ent.get("sha256"):
            file_problems.append(f"sha256_mismatch:{ent['path']}")
    for path in actual:
        if path not in listed_paths:
            file_problems.append(f"unlisted:{path}")
    checks["stats_record_data_files_bound"] = not file_problems and bool(listed)
    metrics["stats_record_file_problems"] = file_problems
    metrics["stats_record_duplicate_paths"] = duplicates

    # ---- inventory fields of every data file vs the actual inventory for the DECLARED subset (FR20-01)
    inv_problems: list[str] = []
    actual_inv: dict[str, Any] = {}
    if rec_eps_set is not None and checks["stats_record_data_files_bound"]:
        try:
            actual_inv = file_inventory(root, sorted(rec_eps_set), [actual[pth] for pth in sorted(listed_paths)])
        except Exception as e:  # noqa: BLE001
            inv_problems.append(f"inventory_error:{type(e).__name__}")
        for path in sorted(listed_paths):
            ent, act = entries[path], actual_inv.get(path)
            if act is None:
                continue
            for fld in INVENTORY_FIELDS:
                if fld not in ent:
                    inv_problems.append(f"{path}:{fld}:missing")
                elif fld == "episodes_present":
                    ok = isinstance(ent[fld], list) and all(isinstance(x, int) and not isinstance(x, bool) for x in ent[fld]) and sorted(ent[fld]) == act[fld]
                    if not ok:
                        inv_problems.append(f"{path}:{fld}:{'invalid' if not isinstance(ent[fld], list) else 'mismatch'}")
                elif fld == "contributes":
                    if not isinstance(ent[fld], bool):
                        inv_problems.append(f"{path}:{fld}:invalid")
                    elif ent[fld] != act[fld]:
                        inv_problems.append(f"{path}:{fld}:mismatch")
                else:
                    if not isinstance(ent[fld], int) or isinstance(ent[fld], bool) or ent[fld] < 0:
                        inv_problems.append(f"{path}:{fld}:invalid")
                    elif ent[fld] != act[fld]:
                        inv_problems.append(f"{path}:{fld}:mismatch")
            if all(f_ in ent for f_ in ("rows_contributing", "contributes")) and isinstance(ent.get("rows_contributing"), int) and isinstance(ent.get("contributes"), bool) and (ent["rows_contributing"] > 0) != ent["contributes"]:
                inv_problems.append(f"{path}:contributes:inconsistent_with_rows_contributing")
        if actual_inv and sum(v["rows_contributing"] for v in actual_inv.values()) == 0:
            inv_problems.append("declared_subset_has_no_rows")
    else:
        inv_problems.append("not_evaluated:split_or_files_unbound")
    checks["stats_record_inventory_bound"] = not inv_problems
    metrics["stats_record_inventory_problems"] = inv_problems

    # ---- metadata files (dataset-version integrity): existence + sha256 + nothing unlisted
    meta_actual = {q.relative_to(root).as_posix(): q for q in _metadata_files(root)}
    meta_listed = rec.get("metadata_files") if isinstance(rec.get("metadata_files"), list) else []
    meta_problems: list[str] = []
    meta_paths: set[str] = set()
    meta_seen = [ent["path"] for ent in meta_listed if isinstance(ent, dict) and isinstance(ent.get("path"), str)]
    for pth in sorted({pth for pth in meta_seen if meta_seen.count(pth) > 1}):
        meta_problems.append(f"duplicate_path:{pth}")
    for ent in meta_listed:
        if not isinstance(ent, dict) or not isinstance(ent.get("path"), str):
            meta_problems.append("malformed_entry")
            continue
        meta_paths.add(ent["path"])
        q = meta_actual.get(ent["path"])
        if q is None:
            meta_problems.append(f"missing:{ent['path']}")
        elif sha256_file(q) != ent.get("sha256"):
            meta_problems.append(f"sha256_mismatch:{ent['path']}")
    for path in meta_actual:
        if path not in meta_paths:
            meta_problems.append(f"unlisted:{path}")
    checks["stats_record_metadata_files_bound"] = not meta_problems and bool(meta_listed)
    metrics["stats_record_metadata_problems"] = meta_problems

    # ---- stats.json sha256
    sf = rec.get("stats_file") if isinstance(rec.get("stats_file"), dict) else {}
    stats_path = root / STATS_REL_PATH
    checks["stats_record_stats_file_bound"] = sf.get("path") == STATS_REL_PATH and stats_path.exists() and sha256_file(stats_path) == sf.get("sha256")

    # ---- keys: same keys, same order, same dims/names/dtype as info.features AND the same order as stats.json
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    rec_keys = rec.get("keys") if isinstance(rec.get("keys"), list) else []
    rk = [k.get("key") for k in rec_keys if isinstance(k, dict)]
    keys_ok = rk == list(keys) and [k.get("order") for k in rec_keys if isinstance(k, dict)] == list(range(len(keys)))
    for ent in rec_keys:
        if not isinstance(ent, dict) or ent.get("key") not in feats:
            keys_ok = False
            continue
        fe = feats[ent["key"]]
        keys_ok = keys_ok and list(ent.get("dims", [])) == list(fe.get("shape", [])) and list(ent.get("names", [])) == list(fe.get("names", []) or []) and ent.get("dtype") == fe.get("dtype")
    stats_key_order = [k for k in stats if k in keys] if isinstance(stats, dict) else []
    checks["stats_record_keys_bound"] = bool(keys_ok and stats_key_order == list(keys))

    # ---- generator: declared fields well-formed; module hash verified only when resolvable locally (FR20-02: declared vs verified)
    gen = rec.get("generator") if isinstance(rec.get("generator"), dict) else {}
    msha, gcommit = gen.get("module_sha256"), gen.get("git_commit")
    declared_ok = isinstance(gen.get("name"), str) and bool(gen.get("name")) and isinstance(gen.get("parameters"), dict) \
        and (msha is None or (isinstance(msha, str) and bool(_HEX64.match(msha)))) and (isinstance(gcommit, str) and (gcommit == "unknown" or bool(_HEX40.match(gcommit))))
    checks["stats_record_generator_declared"] = bool(declared_ok)
    mod = _resolve_module(gen["name"]) if isinstance(gen.get("name"), str) else None
    verified: dict[str, Any] = {"module_resolved_locally": mod is not None}
    if mod is not None and isinstance(msha, str):
        verified["module_sha256_matches_local_source"] = sha256_file(mod) == msha
        checks["stats_record_generator_module_hash_verified"] = verified["module_sha256_matches_local_source"]
    else:
        verified["module_sha256_matches_local_source"] = None   # not verifiable: declared only
    verified["generator_execution_history"] = "unverifiable from the record"
    metrics["stats_record_generator"] = {"declared": {"name": gen.get("name"), "module_sha256": msha, "git_commit": gcommit, "parameters": gen.get("parameters")}, "verified": verified}
    checks["stats_record_conventions_declared"] = rec.get("numeric_conventions") == NUMERIC_CONVENTIONS

    # ---- recompute mean/std/min/max over the DECLARED episodes from the listed files; count REQUIRED and == contributing rows (FR20-01)
    recomputed_ok = False
    count_ok = False
    diffs: dict[str, float] = {}
    count_problems: list[str] = []
    if rec_eps_set and checks["stats_record_data_files_bound"]:
        try:
            rc, _ = compute_statistics(root, sorted(rec_eps_set), list(keys), [actual[pth] for pth in sorted(listed_paths)])
            recomputed_ok, count_ok = True, True
            for k in keys:
                sk = stats.get(k) if isinstance(stats, dict) else None
                if not isinstance(sk, dict):
                    recomputed_ok, count_ok = False, False
                    diffs[k] = float("inf")
                    count_problems.append(f"{k}:stats_missing")
                    continue
                d = 0.0
                for s_ in ("mean", "std", "min", "max"):
                    a, b = np.asarray(sk.get(s_, []), dtype=float), np.asarray(rc[k][s_], dtype=float)
                    d = max(d, float(np.abs(a - b).max()) if a.shape == b.shape and a.size else float("inf"))
                diffs[k] = d
                recomputed_ok = recomputed_ok and d <= tol
                cnt = sk.get("count")
                if "count" not in sk:
                    count_problems.append(f"{k}:count:missing")
                elif not (isinstance(cnt, list) and len(cnt) == 1 and isinstance(cnt[0], int) and not isinstance(cnt[0], bool)):
                    count_problems.append(f"{k}:count:invalid:{cnt!r}")
                elif cnt != rc[k]["count"]:
                    count_problems.append(f"{k}:count:mismatch:stored={cnt[0]},actual={rc[k]['count'][0]}")
            count_ok = not count_problems
        except Exception as e:  # noqa: BLE001
            recomputed_ok, count_ok = False, False
            metrics["stats_record_recompute_error"] = f"{type(e).__name__}: {e}"
    checks["stats_record_recomputed_matches"] = bool(recomputed_ok)
    checks["stats_record_count_present_and_matches"] = bool(count_ok)
    metrics["stats_record_recomputed_max_abs_diff"] = diffs
    metrics["stats_record_count_problems"] = count_problems
    return checks, metrics
