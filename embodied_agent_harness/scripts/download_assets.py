"""Download only the official lightweight asset packs; retain resumable archives."""
import argparse
import concurrent.futures
import json
import subprocess
import time
import zipfile
from pathlib import Path

PACKS = {
    "tex": ("textures", "textures"),
    "tex_generative": ("generative_textures", "generative_textures"),
    "fixtures_lw": ("fixtures_lightwheel", "fixtures"),
    "objs_lw": ("objects_lightwheel", "objects/lightwheel"),
    "objs_objaverse": ("objaverse", "objects/objaverse"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robocasa", type=Path, required=True)
    p.add_argument("--packs", nargs="+", default=list(PACKS)[:4], choices=PACKS)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    assets = args.robocasa / "robocasa/models/assets"
    links = json.loads((assets / "box_links/box_links_assets.json").read_text())
    cache = args.robocasa.parent.parent / "downloads"
    cache.mkdir(exist_ok=True)

    def download(name):
        key, folder = PACKS[name]
        marker = cache / f"{name}.complete.json"
        if marker.exists() and (assets / folder).is_dir():
            return json.loads(marker.read_text())
        archive = cache / f"{name}.zip"
        url = links[key].replace("/s/", "/shared/static/") + ".zip"
        print(f"Downloading {name}", flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "5",
                        "--connect-timeout", "30", "--speed-time", "90",
                        "--speed-limit", "1024", "--continue-at", "-",
                        "--silent", "--show-error", "--output", str(archive), url], check=True)
        destination = (assets / folder).parent
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = (destination / info.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(f"Invalid archive path: {info.filename}")
            z.extractall(destination)
            count = len(z.infolist())
        result = dict(pack=name, source=url, path=str(assets / folder),
                      archive_bytes=archive.stat().st_size, files=count,
                      completed_at=time.time())
        marker.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, args.packs))
    results = [json.loads(path.read_text()) for path in sorted(cache.glob("*.complete.json"))]
    (cache / "assets_manifest.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
