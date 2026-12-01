"""Explicit model download command using only the standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request

BASE_URL = "https://github.com/shila24/hasmishogi/releases/download/"
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
MAX_UNPACKED_SIZE = 4 * 1024 ** 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inventory(model: str, expected_members: dict, asset_kind: str) -> None:
    """Validate the inventory before using any model/member as a filesystem path."""
    if not isinstance(model, str) or not NAME.fullmatch(model):
        raise ValueError("Invalid model name")
    if asset_kind not in ("checkpoint", "nnue"):
        raise ValueError("Unknown model asset kind")
    names = ("weights.hlnnw1", "weights.hlnnw1.json", "config.json", "eval.json") if asset_kind == "nnue" else ("manifest.json", "weights.pt")
    required = {model + "/" + name for name in names}
    if not isinstance(expected_members, dict) or not required <= expected_members.keys():
        raise ValueError("Incomplete checkpoint member inventory")
    for name, checksum in expected_members.items():
        if (not isinstance(name, str) or not name.startswith(model + "/")
                or any(p in ("", ".", "..") for p in name.split("/"))
                or "\\" in name or ":" in name or any(ord(c) < 32 for c in name)
                or not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum)):
            raise ValueError("Unsafe checkpoint member inventory")


def verify_directory(target: Path, model: str, expected_members: dict, asset_kind="checkpoint") -> None:
    """Verify complete installed contents without following links or changing files."""
    validate_inventory(model, expected_members, asset_kind)
    if target.is_symlink() or not target.is_dir():
        raise ValueError(f"Invalid model destination: {target}")
    actual = set()
    directories = {parent.as_posix() for name in expected_members
                   for parent in PurePosixPath(name).parents if parent.as_posix() != "."}
    for path in target.rglob("*"):
        name = model + "/" + path.relative_to(target).as_posix()
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Non-regular model member: {path}")
        if path.is_dir():
            if name not in directories:
                raise ValueError(f"Unexpected model directory: {path}")
            continue
        if name not in expected_members or sha256(path) != expected_members[name]:
            raise ValueError(f"Model member checksum or inventory mismatch: {path}")
        actual.add(name)
    if actual != expected_members.keys():
        raise ValueError(f"Incomplete model destination: {target}")
    if asset_kind == "checkpoint":
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("weights_sha256") != sha256(target / "weights.pt"):
            raise ValueError(f"Checkpoint weights checksum mismatch: {target}")
    else:
        sidecar = json.loads((target / "weights.hlnnw1.json").read_text(encoding="utf-8"))
        if (not isinstance(sidecar, dict) or sidecar.get("format") != "hlnnw1"
                or sidecar.get("bytes") != (target / "weights.hlnnw1").stat().st_size):
            raise ValueError(f"NNUE sidecar mismatch: {target}")
        evidence = json.loads((target / "eval.json").read_text(encoding="utf-8"))
        if not isinstance(evidence, dict) or evidence.get("checkpoint_sha256") != sha256(target / "weights.hlnnw1"):
            raise ValueError(f"NNUE evaluation checksum mismatch: {target}")


def unpack_verified(archive: Path, expected: str, destination: Path, model: str, expected_members: dict, asset_kind="checkpoint"):
    """Verify before parsing; reject every unsafe member before creating model files."""
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("Invalid checksum")
    if sha256(archive) != expected:
        raise ValueError("SHA256 mismatch")
    validate_inventory(model, expected_members, asset_kind)
    if destination.is_symlink():
        raise ValueError("Symlinked destination refused")
    # Resolve OS aliases such as macOS /tmp before creating our private staging directory.
    destination = destination.resolve()
    target = destination / model
    if target.exists() or target.is_symlink():
        raise ValueError(f"Model destination already exists: {target}")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        seen = set()
        total = 0
        for member in members:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or any(p in ("", ".", "..") for p in member.name.split("/"))
                    or "\\" in member.name or ":" in member.name
                    or any(ord(c) < 32 for c in member.name)
                    or not member.isfile() or member.name in seen):
                raise ValueError("Unsafe or duplicate archive member")
            seen.add(member.name)
            if member.name not in expected_members:
                raise ValueError("Unexpected archive member")
            total += member.size
            if total > MAX_UNPACKED_SIZE or member.size < 0:
                raise ValueError("Archive exceeds unpacked size limit")
        if seen != expected_members.keys():
            raise ValueError("Incomplete checkpoint archive member list")
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".model-", dir=destination) as tmp:
            stage = Path(tmp) / model
            stage.mkdir()
            for member in members:
                target_file = stage.joinpath(*PurePosixPath(member.name).parts[1:])
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target_file.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if sha256(target_file) != expected_members[member.name]:
                    raise ValueError("Checkpoint member SHA256 mismatch")
            verify_directory(stage, model, expected_members, asset_kind)
            os.rename(stage, target)


def download(url: str, path: Path, limit: int):
    """Fetch only on explicit command execution, with a bounded response size."""
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as output:
        count = 0
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > limit:
                raise ValueError("Download exceeds declared size")
            output.write(chunk)


def install_model(row: dict, version: str, destination: Path) -> None:
    """Skip a verified installation before making any network request."""
    name, tag = row["name"], row["release_tag"]
    kind = row.get("asset_kind", "checkpoint")
    validate_inventory(name, row["members"], kind)
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", tag):
        raise ValueError("Unsafe release tag")
    if tag != version or row["asset"] != name + ".tar.gz":
        raise ValueError("Model index version or asset mismatch")
    if type(row["size"]) is not int or not 0 < row["size"] <= MAX_UNPACKED_SIZE:
        raise ValueError("Invalid archive size")
    if not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
        raise ValueError("Invalid archive checksum")
    if destination.is_symlink():
        raise ValueError(f"Symlinked destination refused: {destination}")
    target = destination / name
    if target.exists() or target.is_symlink():
        verify_directory(target, name, row["members"], kind)
        print(f"Present (verified): {target}")
        return
    with tempfile.TemporaryDirectory(prefix="hasami-download-") as tmp:
        sums = Path(tmp) / "SHA256SUMS"
        download(BASE_URL + tag + "/SHA256SUMS", sums, 1024 * 1024)
        entries = {}
        for line in sums.read_text(encoding="utf-8").splitlines():
            checksum, filename = line.split()
            if filename in entries:
                raise ValueError("Duplicate SHA256SUMS entry")
            entries[filename] = checksum
        if entries.get(row["asset"]) != row["sha256"]:
            raise ValueError("SHA256SUMS differs from installed model index")
        archive = Path(tmp) / row["asset"]
        download(BASE_URL + tag + "/" + row["asset"], archive, row["size"])
        if archive.stat().st_size != row["size"]:
            raise ValueError("Archive size mismatch")
        unpack_verified(archive, row["sha256"], destination, name, row["members"], kind)
    print(f"Installed: {target}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    index = json.loads((root / "models/index.json").read_text(encoding="utf-8"))
    models = [row for row in index["models"] if args.model is None or row["name"] == args.model]
    if args.model and not models:
        parser.error("Unknown model")
    failures = 0
    for row in models:
        try:
            install_model(row, index["version"], root / "models")
        except (ValueError, OSError, tarfile.TarError, KeyError, TypeError) as exc:
            failures += 1
            print(f"Error for {root / 'models' / row['name']}: {exc}", file=sys.stderr)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
