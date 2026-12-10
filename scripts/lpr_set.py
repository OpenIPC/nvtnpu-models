# lpr_set.py in <out>        : the plate model set unpacked into <out>/onnx under
#                              its names (lpr-world-v2.json, lpr-world-v2-rec.onnx,
#                              lpr-spotter-v13b.onnx, ...) -> the working names
#                              lpr.sh and its scripts use (lpr_rec.onnx, ...,
#                              <out>/lpr_dec.bin, <out>/lpr_manifest.json)
# lpr_set.py out <out> <ext> : the built set back under its names, the networks
#                              ending in <ext>, the manifest as <name>.json --
#                              what a release publishes and a camera installs
#
# A plate model is a set of files named after it, its manifest the entry
# point that names the rest ("files"); majestic loads them by those names
# (its docs/npu-detection.md, "Which model: a named set").
import glob
import json
import os
import sys

NETS = ("spotter", "stn", "rec")


def manifest(path):
    m = json.load(open(path, encoding="utf-8"))
    if not {"name", "files"} <= m.keys() or not {*NETS, "decoder"} <= m["files"].keys():
        raise SystemExit(f"{path}: not a plate model's manifest (name, files)")
    return m


def moves(m, ext, onnx_dir, out):
    f = m["files"]
    pairs = [(os.path.join(onnx_dir, f[n] + ".onnx"), os.path.join(onnx_dir, f"lpr_{n}.onnx"),
              os.path.join(out, f"lpr_{n}{ext}"), os.path.join(out, f[n] + ext)) for n in NETS]
    pairs.append((os.path.join(onnx_dir, f["decoder"]), os.path.join(out, "lpr_dec.bin"),
                  os.path.join(out, "lpr_dec.bin"), os.path.join(out, f["decoder"])))
    if "region" in f:
        pairs.append((os.path.join(onnx_dir, f["region"]), os.path.join(out, "lpr_region.bin"),
                      os.path.join(out, "lpr_region.bin"), os.path.join(out, f["region"])))
    # the STN's pooled head, which the camera runs on the CPU: built here, not
    # a source, and named after its STN as majestic looks for it
    # (<stn>_head.bin beside <stn>.nvtm)
    pairs.append((None, None, os.path.join(out, "lpr_stn_head.bin"),
                  os.path.join(out, f["stn"] + "_head.bin")))
    return pairs


def main():
    mode, out = sys.argv[1], sys.argv[2]
    onnx_dir = os.path.join(out, "onnx")
    if mode == "in":
        found = [p for p in glob.glob(os.path.join(onnx_dir, "lpr-*.json"))]
        if len(found) != 1:
            raise SystemExit(f"{onnx_dir}: {len(found)} plate model manifests, not one")
        m = manifest(found[0])
        for named, working, _, _ in moves(m, "", onnx_dir, out):
            if named:
                os.replace(named, working)
        os.replace(found[0], os.path.join(out, "lpr_manifest.json"))
        print(f"{m['name']}: {', '.join(sorted(m['files'].values()))}")
    elif mode == "out":
        ext = sys.argv[3]
        m = manifest(os.path.join(out, "lpr_manifest.json"))
        for _, _, built, named in moves(m, ext, onnx_dir, out):
            os.replace(built, named)
        os.replace(os.path.join(out, "lpr_manifest.json"), os.path.join(out, m["name"] + ".json"))
        print(f"{m['name']}.json and its files in {out}")
    else:
        raise SystemExit("lpr_set.py in <out> | out <out> <ext>")


if __name__ == "__main__":
    main()
