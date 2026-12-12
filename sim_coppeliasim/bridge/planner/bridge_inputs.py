"""Paths and verified dataset inputs for the bridge compiler."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
SCENE_MANIFEST = INPUTS / "scene_manifest.json"
TARGET_A1, TARGET_A2, TARGET_A3 = 37.20913377385639, 59.854067195182466, 42.89656267195858
REPRO_TOL_S = 1e-4

# Set by compile.py before the Pinocchio backend is imported.
CORPUS = EXCHANGE = CASES = CANDIDATES = None


def configure(corpus, exchange, output):
    global CORPUS, EXCHANGE, CASES, CANDIDATES
    CORPUS, EXCHANGE = Path(corpus).resolve(), Path(exchange).resolve()
    CASES, CANDIDATES = Path(output) / "work", Path(output) / "candidates"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs():
    pins = read_json(INPUTS / "geometry_hashes.json")
    for group, root in (("corpus", CORPUS), ("exchange", EXCHANGE)):
        for filename, expected in pins[group].items():
            path = root / filename
            if not path.is_file():
                raise ValueError(f"Required external geometry file missing: {path}")
            if sha256_file(path) != expected:
                raise ValueError(f"Geometry fingerprint mismatch: {path}")
    return {"verified_geometry_files": sum(map(len, pins.values()))}


def load_layout(layout):
    return read_json(INPUTS / layout / "layout_spec.json")


def load_plan(layout, mode):
    directory = INPUTS / layout / mode
    plan = read_json(directory / "plan.json")
    if plan.get("status") != "solved" or sha256_file(directory / "task.toml") != plan["input_sha256"]:
        raise ValueError(f"Task and symbolic plan disagree for {layout}/{mode}")
    return plan, sha256_file(directory / "plan.json"), directory
