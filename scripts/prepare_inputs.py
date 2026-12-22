"""Verify the development archive and prepare the published S4-FIFO matrix."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "development_inputs.npz"
MATRIX = ROOT / "upstream/hf-s4fifo/cost_matrix.npy"
REVISION = "2767c416e2aa6816bc43d28fdb65aa768bbb1110"
URL = f"https://huggingface.co/spaces/hxia7/s4fifo-api/resolve/{REVISION}/cost_matrix.npy"


def verify(blob, expected, name):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {name}. No files overwritten.")
    print(f"Verified {name}  {expected}")


def main():
    manifest = json.loads((ROOT / "reports/cv/manifest.json").read_text())
    verify(DATA.read_bytes(), manifest["input_sha256"], DATA.name)
    hashes = (ROOT / "references/model.sha256").read_text().splitlines()
    expected, = [line.split()[0] for line in hashes
                 if line.split()[-1] == MATRIX.relative_to(ROOT).as_posix()]
    if MATRIX.exists():
        verify(MATRIX.read_bytes(), expected, MATRIX.name)
        return

    try:
        with urlopen(URL, timeout=30) as response:
            blob = response.read(65536)
    except OSError as exc:
        raise SystemExit(f"Download failed: {exc}\nCopy {URL} to {MATRIX} and retry.") from exc
    verify(blob, expected, MATRIX.name)
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    with MATRIX.open("xb") as output:
        output.write(blob)
    print(f"Saved {MATRIX.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
