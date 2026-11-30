"""Statistics generation record for a LeRobot-v3 dataset: meta/nexarm_stats_record.json (M3, supervisor round 15/18/19 answers).

The record BINDS meta/stats.json to the exact inputs that produced it so that the checker can RECOMPUTE and verify provenance
instead of inferring it from numeric coincidence:
  * the canonical split name and the sorted episode set the statistics were computed over,
  * every data file (path + sha256 + rows + episodes present) and whether it contributed rows to the statistics,
  * the sha256 of meta/stats.json itself,
  * the feature keys in order, with dims and names, exactly as meta/info.json declares them,
  * the numeric conventions (population std ddof=0, float64 accumulation, no non-finite values allowed),
  * the generator (name, module sha256, best-effort git commit) and its parameters.

The record is self-described by the writer and therefore NOT evidence on its own; `verify_stats_record()` recomputes every
binding fail-closed: wrong split, changed data, changed stats, changed key order or a missing file all FAIL. A dataset without
a record keeps the numeric-only provenance labels (unknown provenance); the record never claims real-data origin.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001  pragma: no cover
    pq = None

RECORD_VERSION = 1
RECORD_REL_PATH = "meta/nexarm_stats_record.json"
STATS_REL_PATH = "meta/stats.json"
NUMERIC_CONVENTIONS = {"mean": "arithmetic mean over rows", "std": "population standard deviation (ddof=0)", "min_max": "elementwise over rows",
                       "count": "number of rows that contributed", "accumulation_dtype": "float64", "non_finite_policy": "not allowed (checker fails on NaN/Inf)"}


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


def file_inventory(root: Path, episodes: list[int], files: list[Path] | None = None) -> dict[str, Any]:
    """Per data file: rows, episodes present, rows that belong to `episodes`. Reads only episode_index (never fails on bad values)."""
    if pq is None:  # pragma: no cover
        raise RuntimeError("pyarrow is required")
    files = files if files is not None else _data_files(root)
    ep_set = set(int(e) for e in episodes)
    per_file: dict[str, Any] = {}
    for f in files:
        t = pq.read_table(f, columns=["episode_index"])
        ei = np.asarray(t.column("episode_index").to_pylist())
        sel = np.isin(ei, np.asarray(sorted(ep_set))) if ep_set else np.zeros(len(ei), bool)
        per_file[f.relative_to(root).as_posix()] = {"rows": int(t.num_rows), "episodes_present": sorted(int(x) for x in set(ei.tolist())), "rows_contributing": int(sel.sum())}
    return per_file


def compute_statistics(root: Path, episodes: list[int], keys: list[str], files: list[Path] | None = None) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    """Recompute mean/std(ddof=0)/min/max/count per key over the rows whose episode_index is in `episodes`, reading the given
    data files (default: every data/**.parquet). Returns (stats, per_file_info). Raises on non-finite values or bad shapes."""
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
    """Write meta/nexarm_stats_record.json binding the CURRENT meta/stats.json to its inputs. Call AFTER stats.json and every
    data file are final. The writer records what it was told (episodes / split name) honestly: the checker decides whether
    that matches meta/info.json."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    feats = info.get("features", {})
    files = _data_files(root)
    per_file = file_inventory(root, episodes, files)     # the writer records inventory only; the CHECKER recomputes the statistics
    record = {
        "record_version": RECORD_VERSION,
        "purpose": "binds meta/stats.json to the exact split, data files, keys and generator that produced it; self-described, verified by nexarm_transfer.dataset_check (recomputation) - NOT evidence of real-data origin",
        "split": {"name": split_name, "episodes": sorted(int(e) for e in episodes), "declared_in": "meta/info.json splits"},
        "data_files": [{"path": f.relative_to(root).as_posix(), "sha256": sha256_file(f), **per_file[f.relative_to(root).as_posix()], "contributes": per_file[f.relative_to(root).as_posix()]["rows_contributing"] > 0} for f in files],
        "stats_file": {"path": STATS_REL_PATH, "sha256": sha256_file(root / STATS_REL_PATH)},
        "keys": [{"key": k, "order": i, "dims": list(feats.get(k, {}).get("shape", [])), "names": list(feats.get(k, {}).get("names", []) or []), "dtype": feats.get(k, {}).get("dtype")} for i, k in enumerate(keys)],
        "numeric_conventions": dict(NUMERIC_CONVENTIONS),
        "generator": {"name": generator_name, "module_sha256": sha256_file(generator_module) if generator_module is not None and Path(generator_module).exists() else None,
                      "git_commit": _git_commit(Path(generator_module).parent if generator_module is not None else root), "parameters": parameters},
    }
    p = root / RECORD_REL_PATH
    p.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def verify_stats_record(root: Path, info: dict, stats: dict, train_episodes: set[int], keys: tuple[str, ...], tol: float) -> tuple[dict[str, bool], dict[str, Any]]:
    """Recompute every binding of the record. Returns (checks, metrics); checks are all-False with metrics['stats_record'] =
    'absent' when there is no record (provenance unknown, the caller decides that absence is not a failure)."""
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
    checks["stats_record_readable"] = True
    checks["stats_record_version_supported"] = rec.get("record_version") == RECORD_VERSION
    split = rec.get("split") if isinstance(rec.get("split"), dict) else {}
    rec_eps = split.get("episodes") if isinstance(split.get("episodes"), list) else None
    rec_eps_set = set(int(e) for e in rec_eps) if rec_eps is not None and all(isinstance(e, int) for e in rec_eps) else None
    checks["stats_record_split_matches_info"] = split.get("name") == "train" and rec_eps_set is not None and rec_eps_set == set(train_episodes) and bool(rec_eps_set)
    metrics["stats_record_split"] = {"name": split.get("name"), "episodes": rec_eps, "info_train_episodes": sorted(train_episodes)}
    # data files: every listed file exists with the recorded sha256, and no actual data file is missing from the record
    actual = {f.relative_to(root).as_posix(): f for f in _data_files(root)}
    listed = rec.get("data_files") if isinstance(rec.get("data_files"), list) else []
    file_problems: list[str] = []
    listed_paths: set[str] = set()
    for ent in listed:
        if not isinstance(ent, dict) or not isinstance(ent.get("path"), str):
            file_problems.append("malformed_entry")
            continue
        listed_paths.add(ent["path"])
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
    sf = rec.get("stats_file") if isinstance(rec.get("stats_file"), dict) else {}
    stats_path = root / STATS_REL_PATH
    checks["stats_record_stats_file_bound"] = sf.get("path") == STATS_REL_PATH and stats_path.exists() and sha256_file(stats_path) == sf.get("sha256")
    # keys: same keys, same order, same dims and names as info.features AND the same order as stats.json
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    rec_keys = rec.get("keys") if isinstance(rec.get("keys"), list) else []
    rk = [k.get("key") for k in rec_keys if isinstance(k, dict)]
    keys_ok = rk == list(keys) and [k.get("order") for k in rec_keys] == list(range(len(keys)))
    for ent in rec_keys:
        if not isinstance(ent, dict) or ent.get("key") not in feats:
            keys_ok = False
            continue
        fe = feats[ent["key"]]
        keys_ok = keys_ok and list(ent.get("dims", [])) == list(fe.get("shape", [])) and list(ent.get("names", [])) == list(fe.get("names", []) or []) and ent.get("dtype") == fe.get("dtype")
    stats_key_order = [k for k in stats if k in keys] if isinstance(stats, dict) else []
    keys_ok = keys_ok and stats_key_order == list(keys)
    checks["stats_record_keys_bound"] = bool(keys_ok)
    gen = rec.get("generator") if isinstance(rec.get("generator"), dict) else {}
    checks["stats_record_generator_declared"] = isinstance(gen.get("name"), str) and bool(gen.get("name")) and isinstance(gen.get("parameters"), dict) and isinstance(gen.get("module_sha256"), (str, type(None)))
    checks["stats_record_conventions_declared"] = rec.get("numeric_conventions") == NUMERIC_CONVENTIONS
    # recompute from the RECORD's own episode set over the listed files and compare with stats.json
    recomputed_ok = False
    diffs: dict[str, float] = {}
    if rec_eps_set and checks["stats_record_data_files_bound"]:
        try:
            rc, _ = compute_statistics(root, sorted(rec_eps_set), list(keys), [actual[pth] for pth in sorted(listed_paths)])
            recomputed_ok = True
            for k in keys:
                sk = stats.get(k) if isinstance(stats, dict) else None
                if not isinstance(sk, dict):
                    recomputed_ok = False
                    diffs[k] = float("inf")
                    continue
                d = 0.0
                for s_ in ("mean", "std", "min", "max"):
                    a, b = np.asarray(sk.get(s_, []), dtype=float), np.asarray(rc[k][s_], dtype=float)
                    d = max(d, float(np.abs(a - b).max()) if a.shape == b.shape and a.size else float("inf"))
                cnt_ok = list(sk.get("count", [])) == rc[k]["count"] if "count" in sk else True
                diffs[k] = d
                recomputed_ok = recomputed_ok and d <= tol and cnt_ok
        except Exception as e:  # noqa: BLE001
            recomputed_ok = False
            metrics["stats_record_recompute_error"] = f"{type(e).__name__}: {e}"
    checks["stats_record_recomputed_matches"] = bool(recomputed_ok)
    metrics["stats_record_recomputed_max_abs_diff"] = diffs
    return checks, metrics
