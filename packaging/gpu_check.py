"""Compare GPU and CPU inference inside a built CUDA package.

<bundled python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV dir> <video> <audio>
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    home, video, audio = (Path(a).resolve() for a in sys.argv[1:4])
    app = json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))["app"]
    sys.path.insert(0, str(home / "components" / "app" / app / "main" / "src"))
    from auto_amv.desktop import launcher

    layout = launcher.load_layout(home)
    launcher.prepare_folders(layout)
    launcher.enter_environment(layout, dict(os.environ))

    import cv2
    import numpy as np
    import soundfile
    from auto_amv.pipeline import auto_lyrics_audio as asr, detection, inference, stems

    if not inference.cuda_available():
        print("CUDA is unavailable")
        return 1
    print(f"free GPU memory: {(inference.cuda_free_memory() or 0) / 2**30:.1f} GiB")
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(40):
        capture.set(cv2.CAP_PROP_POS_FRAMES, total * i // 40)
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    capture.release()
    samples = asr.load_audio(audio)

    results = {}
    for device in ("cuda", "cpu"):
        gpu = device == "cuda"
        detector = detection.PersonDetector(layout.models / inference.DETECTOR_MODEL.filename, gpu)
        detector.detect(frames[0])
        t = time.perf_counter()
        boxes = [detector.detect(f) for f in frames]
        det_ms = (time.perf_counter() - t) * 1000 / len(frames)
        assert detector.device == device, detector.device

        with tempfile.TemporaryDirectory() as temp:
            t = time.perf_counter()
            vocals = stems.isolate_vocals(audio, Path(temp), True, enable_gpu=gpu)
            sep_s = time.perf_counter() - t
            used = json.loads((vocals.parent / "cache.json").read_text())["device"]
            assert used == device, f"separation fell back to {used}"
            wave = soundfile.read(str(vocals))[0].ravel()

        recognizer = asr.Recognizer({"runtime": {"worker_threads": 4}}, {"enable_gpu": gpu}, lambda: None, print)
        t = time.perf_counter()
        out = recognizer.transcribe(samples, "ja")
        asr_s = time.perf_counter() - t
        assert recognizer.device == device, recognizer.device
        text = "".join(str(s.get("text", "")) for s in out["segments"])
        results[device] = (boxes, wave, text)
        print(f"{device}: detect {det_ms:.1f} ms/frame, {sum(map(len, boxes))} people; "
              f"separate {sep_s:.1f}s; recognize {asr_s:.1f}s: {text}", flush=True)

    (gb, gw, _), (cb, cw, _) = results["cuda"], results["cpu"]
    same = sum(len(a) == len(b) for a, b in zip(gb, cb))
    corr = float(np.corrcoef(gw, cw)[0, 1])
    print(f"frames with equal counts {same}/{len(frames)}; vocals correlation {corr:.5f}")
    ok = same >= len(frames) * 0.95 and corr > 0.99
    print("GPU CHECK OK" if ok else "GPU CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
