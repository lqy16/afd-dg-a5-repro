"""Fetch six pinned Git snapshots or verify them on an offline machine."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"
LOCK = json.loads((ROOT / "sources.lock.json").read_text())
REPO = "https://github.com/lqy16/afd-plugin.git"
DG = Path("csrc/npu/deep_gemm")
SKIP = Path("afd_plugin/connectors/npu/bin")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, case):
    spec = LOCK[case]
    files = {
        str(p.relative_to(path)): sha(p.read_bytes())
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }
    digest = sha("".join(f"{name} {value}\n" for name, value in files.items()).encode())
    if digest != spec["sha256"] or len(files) != spec["files"]:
        raise ValueError(
            f"{case}: source mismatch in {path}, got {digest}. Prepare a clean source tree."
        )
    if "framework" in spec:
        framework = [
            path / "afd_va035_offline.sh",
            *sorted((path / "recipe/npu/va035").glob("*.py")),
            *sorted((path / "afd_plugin").rglob("*.py")),
        ]
        value = sha(
            "".join(
                f"{p.relative_to(path)} {files[str(p.relative_to(path))]}\n"
                for p in framework
            ).encode()
        )
        kernels = {
            n: h
            for n, h in files.items()
            if Path(n).is_relative_to(DG) and Path(n).suffix in (".hpp", ".cpp", ".py")
        }
        if (
            value != spec["framework"]
            or sha(json.dumps(kernels, sort_keys=True).encode())
            != spec["operator_manifest_sha256"]
        ):
            raise ValueError(f"{case}: measured source manifest mismatch")
    print(f"VERIFIED {case:6} {spec['commit']} {len(files)} files", flush=True)


def fetch():
    SOURCES.mkdir(exist_ok=True)
    todo = []
    for case in LOCK:
        if (SOURCES / case).exists():
            verify(SOURCES / case, case)
        else:
            todo.append(case)
    if not todo:
        return
    with tempfile.TemporaryDirectory(dir=SOURCES) as tmp:
        git = ["git", "-C", tmp]
        subprocess.run([*git, "init", "-q", "--bare"], check=True)
        refs = [f"refs/heads/{LOCK[c]['branch']}:refs/heads/{c}" for c in todo]
        subprocess.run(
            [*git, "fetch", "--depth=1", "--no-tags", REPO, *refs], check=True
        )
        for case in todo:
            spec = LOCK[case]
            actual = subprocess.check_output(
                [*git, "rev-parse", f"refs/heads/{case}"], text=True
            ).strip()
            if actual != spec["commit"]:
                raise ValueError(
                    f"{spec['branch']} moved to {actual}. Refusing to change experiment versions."
                )
            blob = subprocess.check_output(
                [*git, "archive", actual, "--", *spec["paths"]]
            )
            dest = Path(tmp) / "export"
            dest.mkdir()
            with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
                for item in archive:
                    rel = Path(item.name)
                    if (
                        rel.is_absolute()
                        or ".." in rel.parts
                        or not (item.isfile() or item.isdir())
                    ):
                        raise ValueError(f"Unexpected archive entry {item.name}")
                    if (
                        not item.isfile()
                        or rel.is_relative_to(SKIP)
                        or rel.suffix == ".md"
                        or rel.name == "sweep_cann.sh"
                    ):
                        continue
                    path = dest / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(item) as src, path.open("wb") as target:
                        shutil.copyfileobj(src, target)
                    path.chmod(item.mode & 0o755)
            verify(dest, case)
            dest.rename(SOURCES / case)


def pack():
    fetch()
    out = ROOT / "dist" / "afd-dg-a5-repro.tar.gz"
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w:gz") as bundle:
        for entry in [
            "LICENSE",
            "README.md",
            "sources.lock.json",
            "prepare.py",
            "a5.sh",
            "run.py",
            "docs",
            "analysis",
            "data",
            "reference",
            *["sources/" + key for key in LOCK],
        ]:
            path = ROOT / entry
            if not path.exists():
                raise FileNotFoundError(path)
            for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
                if f.is_file() and "__pycache__" not in f.parts:
                    bundle.add(f, arcname="afd-dg-a5-repro/" + str(f.relative_to(ROOT)))
    checksum = sha(out.read_bytes())
    out.with_suffix(".gz.sha256").write_text(f"{checksum}  {out.name}\n")
    print("PACKED", out, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "verify", "pack"])
    action = parser.parse_args().action
    if action == "pack":
        pack()
    elif action == "fetch":
        fetch()
    else:
        for name in LOCK:
            verify(SOURCES / name, name)
