"""Download ESC-50 (about 600 MB) into data/ESC-50."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def main():
    data = Path(__file__).resolve().parent.parent / "data"
    target = data / "ESC-50"
    if target.exists():
        print(f"{target} already exists")
        return
    data.mkdir(exist_ok=True)
    archive = data / "esc50.zip"
    print("Downloading ESC-50...")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(data)
    shutil.move(data / "ESC-50-master", target)
    archive.unlink()
    print(f"Done: {target}")


if __name__ == "__main__":
    main()
