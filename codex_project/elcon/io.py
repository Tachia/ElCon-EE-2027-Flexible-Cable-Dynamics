"""Atomic writes and independent checksum validation."""

import hashlib
import json
import shutil
import uuid
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, lambda tmp: tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def write_csv(path, frame):
    compression = "gzip" if path.suffix == ".gz" else None
    atomic(path, lambda tmp: frame.to_csv(tmp, index=False, compression=compression))


def save_arrays(path, **arrays):
    def write(temp):
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    atomic(path, write)


def stack_records(rows):
    if not rows:
        return {"step": np.empty(0, dtype=np.int64)}
    keys = dict.fromkeys(key for row in rows for key in row)
    arrays = {}
    for key in keys:
        template = next(row[key] for row in rows if key in row)
        missing = np.full(np.shape(template), np.nan)
        arrays[key] = np.stack([row.get(key, missing) for row in rows])
    return arrays


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_zip(root, destination, required, *, name_for=None, include_resume=False):
    files = {
        p.relative_to(root).as_posix(): p for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".partial") and
        (include_resume or "resume" not in p.relative_to(root).parts) and p.name not in {"sha256.json","archive_layout.json"}
    }
    if missing := sorted(set(required) - files.keys()):
        raise RuntimeError(f"Missing required artifacts: {missing}")
    if empty := sorted(name for name, path in files.items() if not path.stat().st_size):
        raise RuntimeError(f"Empty artifacts: {empty}")
    if name_for:
        layout = {name_for(name):name for name in files}
        if len(layout)!=len(files):
            raise RuntimeError("Duplicate archive paths")
        write_json(root/"archive_layout.json",layout)
        files = {name:files[logical] for name,logical in layout.items()}
        files["archive_layout.json"] = root/"archive_layout.json"
    manifest = {name: digest(path) for name, path in sorted(files.items())}
    write_json(root / "sha256.json", manifest)
    files["sha256.json"] = root / "sha256.json"

    def build(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, source in sorted(files.items()):
                archive.write(source, name)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None or set(archive.namelist()) != set(files):
                raise RuntimeError("ZIP CRC or inventory verification failed")
            for name, expected in manifest.items():
                with archive.open(name) as member:
                    if hashlib.file_digest(member, "sha256").hexdigest() != expected:
                        raise RuntimeError(f"ZIP SHA-256 mismatch: {name}")

    atomic(destination, build)
    return destination



def restore_verified(archive_path, destination, *, categorized=False):
    """Stream-check each member before publishing a new output tree."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    staging = destination.with_name(destination.name+".restore-"+uuid.uuid4().hex)
    staging.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            manifest = json.loads(archive.read("sha256.json"))
            if len(archive.namelist())!=len(manifest)+1 or set(archive.namelist())!=set(manifest)|{"sha256.json"}:
                raise RuntimeError("Archive inventory mismatch")
            if categorized:
                raw = archive.read("archive_layout.json")
                if hashlib.sha256(raw).hexdigest()!=manifest["archive_layout.json"]:
                    raise RuntimeError("Invalid archive layout hash")
                layout = json.loads(raw)
                if set(layout)!=set(manifest)-{"archive_layout.json"} or len(set(layout.values()))!=len(layout):
                    raise RuntimeError("Invalid archive layout")
            else:
                layout = {name:name for name in manifest}
                if not {"run_identity.json","status.json"}.issubset(layout):
                    raise RuntimeError("Recovery archive lacks run identity or status")
            for name, logical in layout.items():
                rel = PurePosixPath(logical)
                target = staging.joinpath(*rel.parts)
                if rel.is_absolute() or "\\" in logical or not target.resolve().is_relative_to(staging.resolve()):
                    raise RuntimeError(f"Unsafe archive member: {logical}")
                target.parent.mkdir(parents=True,exist_ok=True)
                h = hashlib.sha256()
                with archive.open(name) as src,target.open("xb") as dst:
                    while block := src.read(1024*1024):
                        h.update(block)
                        dst.write(block)
                if h.hexdigest()!=manifest[name]:
                    raise RuntimeError(f"SHA-256 mismatch: {name}")
        staging.replace(destination)
    finally:
        if staging.exists() and staging.resolve().parent==destination.parent.resolve():
            shutil.rmtree(staging)
    return destination
