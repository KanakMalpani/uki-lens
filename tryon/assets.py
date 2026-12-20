"""Integrity checked setup for the local try-on model assets."""
import hashlib
import os
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "models" / "live"
MAX_BYTES = 250_000_000
TIMEOUT = 90

# Relative to LIVE. Every file is pinned to its expected content hash.
ASSETS = {
    "modules/__init__.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/__init__.py", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "modules/appearance_feature_extractor.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/appearance_feature_extractor.py", "106131d0f20036d9418167911c63eddfd901552c9942d8c55c92afc6e41bc7c1"),
    "modules/convnextv2.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/convnextv2.py", "477a1c0005d6d126ed29dee8cba387a7993050f67d0ac88a80381ac7a879c4c3"),
    "modules/dense_motion.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/dense_motion.py", "941cef6bf200a600c0e58e0a8e119eecfb1224e02b1fdc80e871817db28f427f"),
    "modules/motion_extractor.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/motion_extractor.py", "9c2397ce43c81bd38377dfb539765bb51f3999c58b72c61309724a5fc0fb66a0"),
    "modules/spade_generator.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/spade_generator.py", "2c8efda8979a0eb3f68c6fa0e1185e4360b42319c078d5420b5bb72255d7785a"),
    "modules/util.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/util.py", "15c209b3951ff7b739fb5b7c518711005dffb298e4afc2fbdeb49b528f9a177f"),
    "modules/warping_network.py": ("https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/src/modules/warping_network.py", "0ed1c96263c58e0be8cae8a921a83ed777bcf561e67f060c5b1364e2b00b1f3f"),
    "appearance_feature_extractor.pth": ("https://huggingface.co/KwaiVGI/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/appearance_feature_extractor.pth", "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5"),
    "motion_extractor.pth": ("https://huggingface.co/KwaiVGI/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/motion_extractor.pth", "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5"),
    "spade_generator.pth": ("https://huggingface.co/KwaiVGI/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/spade_generator.pth", "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee"),
    "warping_module.pth": ("https://huggingface.co/KwaiVGI/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/warping_module.pth", "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282"),
}
EXTRA_ASSETS = {
    ROOT / "data" / "models" / "lama.pt": ("https://huggingface.co/JosephCatrambone/big-lama-torchscript/resolve/7dfbdc6dc27602d370909e8688f8f84404a1f995/lama.pt", "79ed9fa18680ca19a269eb88fc4f708fb6580197b2220a51d3e000eb0ffdf33b"),
    ROOT / "data" / "models" / "studio.tflite": ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite", "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
    ROOT / "data" / "models" / "sface.onnx": ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and _sha256(path) == expected:
        return
    temp = path.with_name(path.name + ".download")
    try:
        digest = hashlib.sha256()
        count = 0
        with urllib.request.urlopen(url, timeout=TIMEOUT) as response, temp.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                if count > MAX_BYTES:
                    raise RuntimeError("Asset exceeds size limit: " + str(path))
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != expected:
            raise RuntimeError("Downloaded asset failed SHA-256 verification: " + str(path))
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def ensure_assets():
    """Ensure every pinned asset exists and is verified; return the LivePortrait directory."""
    for relative, (url, digest) in ASSETS.items():
        _ensure(LIVE / relative, url, digest)
    for path, (url, digest) in EXTRA_ASSETS.items():
        _ensure(path, url, digest)
    return LIVE.resolve()


if __name__ == "__main__":
    print(ensure_assets())
