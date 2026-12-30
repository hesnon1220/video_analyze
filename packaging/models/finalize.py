"""Add licenses, NOTICE and SHA256SUMS to the release folder and pin the files in the catalog."""
import json
import shutil

from common import HERE, PIPELINE, RELEASE, ROOT, SOURCES, arguments, fetch, sha256

LICENSES = ROOT / "packaging" / "licenses"
OCR = "https://huggingface.co/PaddlePaddle/"
DET = OCR + "PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/"
REC = OCR + "PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/"
NOTICE_FILES = {"transnetv2": "TransNetV2-LICENSE.txt", "beat_this": "BeatThis-LICENSE.txt",
                "siglip2": "Apache-2.0-LICENSE.txt"}


def main() -> None:
    args = arguments(__doc__)

    def own(name: str) -> dict:
        path = args.out / name
        return {"file": name, "release": RELEASE, "sha256": sha256(path), "size": path.stat().st_size}

    catalog = {
        "text_detect": {
            "label": "文字偵測", "license": "Apache-2.0", "install": ["cpu", "cuda"], "gpu_mb": 768, "batch": 8,
            "onnx": [{"file": "ppocrv6_small_det.onnx", "url": DET + "inference.onnx",
                      "sha256": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
                      "size": 9880512}],
        },
        "text_rec": {
            "label": "文字複核", "license": "Apache-2.0", "install": ["cpu", "cuda"], "gpu_mb": 768, "batch": 8,
            "onnx": [{"file": "ppocrv6_small_rec.onnx", "url": REC + "inference.onnx",
                      "sha256": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
                      "size": 21159378}],
            "shared": [{"file": "ppocrv6_small_rec.yml", "url": REC + "inference.yml",
                        "sha256": "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
                        "size": 150579}],
        },
        "transnet": {
            "label": "場景偵測", "license": "MIT", "install": ["cuda"], "gpu_mb": 1024, "batch": 8,
            "network": "transnetv2:TransNetV2", "half": False,
            "torch": [own("transnetv2.safetensors")], "onnx": [own("transnetv2.onnx")],
        },
        "beat_this": {
            "label": "拍點偵測", "license": "MIT", "install": ["cpu", "cuda"], "gpu_mb": 1024, "batch": 4,
            "network": "beat_this:BeatThis", "half": False,
            "torch": [own("beat_this_final0.safetensors")], "onnx": [own("beat_this_final0.onnx")],
        },
        "semantic": {
            "label": "畫面語意", "license": "Apache-2.0", "install": [], "gpu_mb": 1024, "batch": 32,
            "network": "siglip:VisionEncoder", "half": True,
            "torch": [own("siglip2_vision.safetensors")], "onnx": [own("siglip2_vision.onnx")],
        },
        "semantic_text": {
            "label": "歌詞語意", "license": "Apache-2.0", "install": [], "gpu_mb": 1280, "batch": 32,
            "network": "siglip:TextEncoder", "half": True,
            "torch": [own("siglip2_text.safetensors")], "onnx": [own("siglip2_text.onnx")],
            "shared": [own("siglip2_tokenizer.json")],
        },
    }

    notice, reports = [f"Converted model weights distributed with AutoAMV ({RELEASE}).", ""], {}
    for model, source in SOURCES.items():
        target = NOTICE_FILES[model]
        origin = fetch(args.work, model, "LICENSE") if "LICENSE" in source["files"] else LICENSES / target
        shutil.copyfile(origin, args.out / target)
        notice += [f"## {source['title']}", f"Author: {source['author']}", f"Source: {source['homepage']}",
                   f"Revision: {source['commit']}", f"License: {source['license']} ({target})",
                   f"Changes: {source['changes']}", ""]
        reports[model] = json.loads((args.work / f"report-{model}.json").read_text(encoding="utf-8"))
    (args.out / "NOTICE.txt").write_text("\n".join(notice), encoding="utf-8", newline="\n")
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(args.out.iterdir()) if p.name != "SHA256SUMS")
    (args.out / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    (PIPELINE / "model_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")
    (HERE / f"{RELEASE}.report.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8",
                                                 newline="\n")
    print(sums)


if __name__ == "__main__":
    main()
