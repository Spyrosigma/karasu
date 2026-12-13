import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    manifest = json.loads((MODELS / "manifest.json").read_text())
    for name, entry in manifest.items():
        target = MODELS / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]:
            print(f"Verified {name}")
            continue
        with NamedTemporaryFile(dir=MODELS) as temporary:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "90",
                    "--output",
                    temporary.name,
                    entry["url"],
                ],
                check=True,
            )
            payload = Path(temporary.name).read_bytes()
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {name}")
        with NamedTemporaryFile(dir=MODELS, delete=False) as verified:
            verified.write(payload)
        Path(verified.name).replace(target)
        print(f"Downloaded and verified {name}")


if __name__ == "__main__":
    main()
