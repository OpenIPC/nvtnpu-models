#!/usr/bin/env python3
"""manifest.py <out-dir> [manifests.json]

Writes <out>/<name>.json for each model in manifests.json: "classes", what
each of a detector's class channels is to the camera (human, vehicle,
animal), and the "model" block -- name, revision, output type, labels (a
text model's charset), input, uncertain range and files with their sha256;
for a model whose maps the camera decodes by a description ("decode", the
face detectors' and the face recognizer's), that and "outputs", each
output's shape and scale. Adapted from
OpenIPC/xmnpu-models' scripts/manifest.py; there are no operating points
("presets") yet, so the camera uses its default thresholds.

Run after the models are in <out>, before SHA256SUMS. Running it twice gives
the same files.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

OUTPUTS = {"boxes", "quads", "text", "classes", "mask", "faces", "embedding"}
CLASSES = {"human", "vehicle", "animal", "other"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tensors(path):
    """The outputs of a .nvtm (FORMAT.md): name -> {"shape": [C, H, W], "scale": float}."""
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 20)[0]
    out = {}
    for i in range(n):
        name, _, c, h, w, _, flags, scale = struct.unpack_from("<32sIHHHBBf", b, 32 + 48 * i)
        if not flags & 1:
            out[name.rstrip(b"\0").decode()] = {"shape": [c, h, w], "scale": scale}
    return out


def check(name, m):
    if m.get("output") not in OUTPUTS:
        raise SystemExit(f"{name}: output must be one of {sorted(OUTPUTS)}")
    if m["output"] == "text" and not m.get("charset"):
        raise SystemExit(f"{name}: a text model needs its charset")
    if m["output"] != "text" and not m.get("labels"):
        raise SystemExit(f"{name}: no labels")
    if m["output"] == "boxes" and (len(m.get("classes", [])) != len(m["labels"]) or not set(m["classes"]) <= CLASSES):
        raise SystemExit(f"{name}: a detector needs one class of {sorted(CLASSES)} per label")
    if not isinstance(m.get("rev"), int) or m["rev"] < 1:
        raise SystemExit(f"{name}: rev must be a positive integer")
    if not m.get("files"):
        raise SystemExit(f"{name}: no files")
    if m["output"] in ("faces", "embedding") and not m.get("decode"):
        raise SystemExit(f"{name}: a face detector or recognizer needs its decode")


def main():
    out = Path(sys.argv[1])
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "manifests.json"
    manifests = {k: v for k, v in json.loads(src.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    for name, m in manifests.items():
        check(name, m)
        missing = [f for f in m["files"] if not (out / f).is_file()]
        if missing:
            raise SystemExit(f"{name}: {', '.join(missing)} not in {out}")
        path = out / f"{name}.json"
        # a plate model's .json is its own manifest (lpr_set.py): the model
        # block goes into it, and the alphabet there and here are one list
        doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if "chars" in doc and m.get("charset") != doc["chars"]:
            raise SystemExit(f"{name}: charset in manifests.json is not {path.name}'s chars")
        if "classes" in m:
            doc["classes"] = m["classes"]
        block = {"name": name, "rev": m["rev"], "output": m["output"]}
        for k in ("labels", "charset", "input", "decode"):
            if k in m:
                block[k] = m[k]
        block["uncertain"] = m["uncertain"]
        if "decode" in m:
            # maps the camera decodes itself: each one's shape and scale, as
            # the .nvtm's tensor table has them
            block["outputs"] = tensors(out / m["files"][0])
        block["files"] = {f: sha256(out / f) for f in m["files"]}
        doc["model"] = block
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"{name}.json: {m['output']}, rev {m['rev']}, {len(block['files'])} file(s)")


if __name__ == "__main__":
    main()
