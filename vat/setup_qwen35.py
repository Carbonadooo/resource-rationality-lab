"""Download the pinned GGUF and a matching local llama-server without Python packages."""
import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .run_local import ROOT

MODEL = "unsloth/Qwen3.5-9B-GGUF"
REVISION = "3885219b6810b007914f3a7950a8d1b469d598a5"
GGUF = "Qwen3.5-9B-Q5_K_M.gguf"
MODEL_SHA256 = "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c"
BUILD = "b13407"
MODEL_PATH = ROOT / "models/qwen35" / GGUF
RUNTIME_DIR = ROOT / ".runtime" / ("llama-" + BUILD)
BINARY = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
MODEL_REFERENCE = RUNTIME_DIR.parent / "qwen35-model-path.txt"

# https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13407
HASHES = {
    "cudart-llama-b13407-bin-ubuntu-cuda-12.8-x64.tar.gz": "58b7632969b6b92ce58f6ca0e615d3622680dc4a2f24635eb42d1008d911e8c0",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b13407-bin-macos-arm64.tar.gz": "bba429332ca6a3f5f3f08b071998f5157049c3fd9dedfd4cf3da2d31ebe2ac5d",
    "llama-b13407-bin-ubuntu-cuda-12.8-x64.tar.gz": "76ecb40aeeac28d3eef57b426a8350ba8bcd0aedfd497468ecbc00007dc39139",
    "llama-b13407-bin-ubuntu-x64.tar.gz": "1027dded6c4e887996b1efe42d0b1e2e33ad771979ebe8b85e9450d9767a37d8",
    "llama-b13407-bin-win-cpu-x64.zip": "b7b6f662e356df2e35a6ed129361c509f5e79b552aad1f8afe55c6d38160cba1",
    "llama-b13407-bin-win-cuda-12.4-x64.zip": "32b813d93540c06ea6da34d48e738d1b61d03e18ad8804bc74598182263a1dfb",
    "llama-b13407-bin-win-cuda-13.5-x64.zip": "c4a25e77c8136c066a4868ff5e6409c5839722e765551764ba6fbdc886fec1f0"
}


def default_model():
    if not MODEL_PATH.is_file() and MODEL_REFERENCE.is_file():
        return Path(MODEL_REFERENCE.read_text(encoding="utf-8").strip())
    return MODEL_PATH


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archives(backend):
    system, cpu = platform.system(), platform.machine().lower()
    if system == "Darwin" and cpu == "arm64" and backend == "auto":
        return ["llama-b13407-bin-macos-arm64.tar.gz"]
    if system not in ("Windows", "Linux") or cpu not in ("x86_64", "amd64"):
        raise ValueError("Use --model-only and provide a native llama-server via --server.")
    if backend == "auto":
        backend = "cuda" if shutil.which("nvidia-smi") else "cpu"
    if system == "Windows":
        if backend == "cpu":
            return ["llama-b13407-bin-win-cpu-x64.zip"]
        version = "12.4" if backend == "cuda12" else "13.5"
        return [f"llama-b13407-bin-win-cuda-{version}-x64.zip",
                f"cudart-llama-bin-win-cuda-{version}-x64.zip"]
    if backend == "cpu":
        return ["llama-b13407-bin-ubuntu-x64.tar.gz"]
    return ["llama-b13407-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "cudart-llama-b13407-bin-ubuntu-cuda-12.8-x64.tar.gz"]


def fetch(url, dest, expected):
    """Resume interrupted downloads, verify before publishing, never replace a different file."""
    if dest.exists():
        if digest(dest) != expected:
            raise ValueError(f"Unexpected SHA-256 for {dest}. Move it aside before downloading.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    req = Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    print(f"Downloading {dest.name} from byte {start}", flush=True)
    with urlopen(req, timeout=180) as response:
        if response.status == 206 and not response.getheader("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError("Inconsistent download range")
        with partial.open("ab" if response.status == 206 else "wb") as stream:
            shutil.copyfileobj(response, stream, 1024 * 1024)
    if digest(partial) != expected:
        raise ValueError(f"Checksum mismatch for {partial}. Check the download and retry.")
    partial.replace(dest)


def install(backend, cache):
    files = archives(backend)
    for name in files:
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
        fetch(f"{base}/{name}", cache / name, HASHES[name])
    # Extract only verified archives in a private staging directory before installing.
    RUNTIME_DIR.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNTIME_DIR.parent) as tmp:
        stage = Path(tmp)
        for name in files:
            if name.endswith(".zip"):
                with ZipFile(cache / name) as z:
                    z.extractall(stage)
            else:
                if not hasattr(tarfile, "data_filter"):
                    raise ValueError("Use an updated Python 3.12+ to unpack the runtime.")
                with tarfile.open(cache / name) as tar:
                    tar.extractall(stage, filter="data")
        binary, = stage.rglob(BINARY)
        if RUNTIME_DIR.exists():
            raise ValueError(f"Runtime directory already exists: {RUNTIME_DIR}. Use a fresh directory.")
        folder = binary.parent
        # The CUDA runtime can have its own top-level folder in Linux releases.
        for lib in stage.rglob("libcu*.so*"):
            if lib.is_file() and lib.parent != folder and not (folder / lib.name).exists():
                shutil.copy2(lib, folder / lib.name)
        folder.rename(RUNTIME_DIR)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("auto", "cuda", "cuda12", "cpu"), default="auto")
    ap.add_argument("--model-only", action="store_true", help="Use your own llama.cpp build")
    ap.add_argument("--cache", type=Path, default=RUNTIME_DIR.parent / "downloads")
    ap.add_argument("--model", type=Path, default=default_model(),
                    help="Verify and remember an existing GGUF in another checkout")
    args = ap.parse_args()
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{GGUF}?download=true"
    try:
        if not args.model_only:
            if not (RUNTIME_DIR / BINARY).is_file():
                install(args.backend, args.cache)
            subprocess.run([str(RUNTIME_DIR / BINARY), "--version"], check=True, timeout=30)
        fetch(url, args.model, MODEL_SHA256)
        if args.model.resolve() != MODEL_PATH.resolve():
            MODEL_REFERENCE.parent.mkdir(parents=True, exist_ok=True)
            MODEL_REFERENCE.write_text(str(args.model.resolve()), encoding="utf-8")
        print(f"Verified {args.model}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
