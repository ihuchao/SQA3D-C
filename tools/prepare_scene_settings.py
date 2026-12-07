"""Build the frozen private input root from explicitly supplied, authorized files."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "sqa3dc_compound/pins.json").read_bytes())
INDEX = ROOT / "public_metadata/v1_output_checksums.json"
QUESTIONS_SHA = "71b167011f86a9310dc6ec75f225a0057a5010d6b7dee4b6a70530e4fb87d2fd"
ALIGN = "scannet_axis_align_matrix_trainval.pkl"
MANIFEST = "scene_settings.jsonl"
COLUMNS = ["pth_sha256", "pth_bytes", "bin_sha256", "bin_bytes"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_index(index):
    require(set(index) == {"schema", "scene_order", "columns", "settings"}
            and index["schema"] == "sqa3dc-v1-output-checksums-1"
            and index["scene_order"] == "ascending processed scene identifier"
            and index["columns"] == COLUMNS, "Unexpected historical checksum index schema")
    table = index["settings"]
    require(set(table) == set(PINS["v1_order"]), "Incomplete historical settings")
    for entries in table.values():
        require(isinstance(entries, list) and len(entries) == 67, "Incomplete historical scene ordinals")
        for row in entries:
            require(isinstance(row, list) and len(row) == 4 and
                    all(type(x) is int and x > 0 for x in row[1::2]) and
                    all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in row[::2]),
                    "Invalid historical checksum tuple")
    return table


def question_map(path):
    require(path.is_file(), "Missing authorized processed test question member; see docs/real_data_setup.md")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == QUESTIONS_SHA, "Processed test question member SHA mismatch")
    groups = defaultdict(list)
    unique = set()
    for item in map(json.loads, data.splitlines()):
        scene, qid = item["scene_id"], item["question_id"]
        require(re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", scene) and qid not in unique, "Invalid test mapping")
        unique.add(qid)
        groups[scene].append(qid)
    require(len(unique) == 3519 and len(groups) == 67, "Incomplete test mapping")
    return groups


def reference(path, sha, size):
    return dict(path=path, sha256=sha, bytes=size)


def manifest_bytes(groups, clean, table):
    result = bytearray()
    scenes = sorted(groups)
    # The V1 serializer used insertion order, default JSON separators and CRLF.
    for setting in PINS["v1_order"]:
        family, severity = setting.split("__")
        for i, scene in enumerate(scenes):
            pth, sp = clean[scene]
            hp, npth, hb, nbin = table[setting][i]
            key = f"20260628|{scene}|{family}|{severity}|0".encode("ascii")
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            prefix = f"{family}/{severity}/"
            row = dict(scene_id=scene, setting=setting, split="test", corruption=family, severity=severity,
                       parameters=PINS["v1_parameters"][family][severity], seed=str(seed), replicate_id=0,
                       question_ids=groups[scene], clean_scene=pth, clean_superpoint=sp,
                       degraded_scene=reference(prefix + pth["path"], hp, npth),
                       degraded_superpoint=reference(prefix + sp["path"], hb, nbin))
            result.extend((json.dumps(row, ensure_ascii=True) + "\r\n").encode("ascii"))
    return bytes(result)


def prepare(clean_root, questions, alignment, output):
    clean_root = clean_root.resolve()
    require(not output.is_symlink() and not output.exists(), "Output already exists; choose a new private directory")
    output = output.resolve()
    require(output.parent.is_dir() and not output.is_relative_to(ROOT) and not output.is_relative_to(clean_root),
            "Output needs an existing private parent outside the checkout and Clean tree")
    groups = question_map(questions)
    require(clean_root.is_dir(), "Missing authorized extracted Clean directory (val/ and super_points/)")
    require(alignment.is_file(), "Missing authorized alignment file")
    require(file_sha(alignment) == PINS[ALIGN], "Alignment SHA mismatch")
    table = check_index(json.loads(INDEX.read_bytes()))
    try:
        import torch
        from sqa3dc_compound.external import load
    except ImportError as exc:
        raise ValueError("Install the package with its real extra for the frozen PTH reader") from exc

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sqa3dc-") as tmp:
        ready = Path(tmp) / "inputs"
        private = ready / "private_clean"
        for subdir in ["val", "super_points"]:
            (private / subdir).mkdir(parents=True)
        (ready / "metadata").mkdir()
        shutil.copyfile(alignment, private / ALIGN)
        require(file_sha(private / ALIGN) == PINS[ALIGN], "Alignment copy SHA mismatch")
        clean = {}
        for scene in sorted(groups):
            refs = []
            for name in (f"val/{scene}.pth", f"super_points/{scene}.bin"):
                source = (clean_root / name).resolve()
                require(source.is_relative_to(clean_root) and source.is_file(), "Missing or external Clean member: " + name)
                target = private / name
                shutil.copyfile(source, target)
                refs.append(reference(name, file_sha(target), target.stat().st_size))
            clean[scene] = refs
        data = manifest_bytes(groups, clean, table)
        require(hashlib.sha256(data).hexdigest() == PINS[MANIFEST], "Frozen manifest SHA mismatch; check Clean members and checksum index")
        (ready / "metadata" / MANIFEST).write_bytes(data)
        for scene in sorted(groups):
            load(ready, scene)  # Same byte pins, PTH/BIN schema and alignment checks as generate.
        require(not output.exists() and not output.is_symlink(), "Output already exists")
        ready.rename(output)
    return dict(scenes=67, settings=15, rows=1005, verified_clean_files=134, manifest_sha256=PINS[MANIFEST])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-root", required=True, type=Path, help="extracted upstream directory with val/ and super_points/")
    ap.add_argument("--questions", required=True, type=Path, help="exact processed sqa3d_test_question.json member")
    ap.add_argument("--alignment", type=Path, help="default: alignment pickle in --clean-root")
    ap.add_argument("--output", required=True, type=Path, help="new private input root; never inside the checkout")
    args = ap.parse_args()
    try:
        print(json.dumps(prepare(args.clean_root, args.questions, args.alignment or args.clean_root / ALIGN, args.output)))
    except (OSError, ValueError) as exc:
        ap.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
