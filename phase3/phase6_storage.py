"""Byte budgets for Phase 6 data and temporary artifacts."""
import os
import shutil
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

LIMIT = 2_000_000_000
BUFFER = 1_048_576
TRACK_RESERVE = 500_000  # 256 × 133 × 3 float32 values plus NPZ overhead.


def reserve(output, additional=0, root=None):
    output = output.resolve()
    root = root.resolve() if root else output.parent
    if not output.is_relative_to(root):
        raise ValueError("Output must be inside the Phase 6 storage root")
    existing = sum(path.stat().st_size for path in root.rglob("*") if path.is_file() and not path.is_symlink())
    drive = next(path for path in (root, *root.parents) if path.exists())
    free = shutil.disk_usage(drive).free
    if additional < 0 or existing + additional > LIMIT or free < additional + BUFFER:
        raise ValueError(f"Phase 6 storage budget exceeded (used {existing}, requested {additional}, free {free} bytes)")
    return dict(used_bytes=existing, reserved_bytes=additional, free_bytes=free, limit_bytes=LIMIT)


def archive_reader(args):
    from range_zip import RangedFile

    mount = Path("/workspace")
    if (os.name != "posix" or not mount.is_mount() or not args.output.resolve().is_relative_to(mount)
            or not args.storage_root or not args.storage_root.resolve().is_relative_to(mount)):
        raise ValueError("Range retrieval requires an explicit storage root on the mounted RunPod /workspace volume")
    limit = args.transfer_mib * BUFFER
    if not 0 < limit <= LIMIT:
        raise ValueError("Range transfer limit must be positive and within 2 GB")
    reserve(args.output, BUFFER, args.storage_root)
    if args.official_archive:
        from how2sign_ranges import official_archive

        return official_archive(args.dataset, limit)
    endpoint = urlsplit(args.archive_url)
    if endpoint.scheme != "https" or not endpoint.hostname or not args.archive_bytes or args.archive_bytes < 1:
        raise ValueError("Supply an authorized HTTPS ZIP endpoint and its exact size")
    reader = RangedFile([(args.archive_url, args.archive_bytes)], BUFFER, transfer_limit=limit)
    return ZipFile(reader)


def members_for(archive, filenames):
    selected = {}
    for entry in archive.infolist():
        name = Path(entry.filename).name
        if name not in filenames:
            continue
        if name in selected:
            raise ValueError(f"Ambiguous ZIP member {name}")
        selected[name] = entry
    if selected.keys() != filenames:
        raise ValueError("ZIP does not contain all requested official source filenames")
    return selected


def fetch_member(archive, entry, destination):
    with archive.open(entry) as source, destination.open("xb") as handle:
        shutil.copyfileobj(source, handle, BUFFER)
    if destination.stat().st_size != entry.file_size:
        raise OSError("Archive member size mismatch")
