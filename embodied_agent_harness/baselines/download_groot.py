"""Fetch only official GR00T inference artifacts through a direct Chinese mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REPO = "robocasa/robocasa365_checkpoints"
MIRROR = "https://hf-mirror.com"
PREFIX = "gr00t_n1-5/foundation_model_learning/target_posttraining"
GROUPS = ("composite_seen", "composite_unseen")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_json(url):
    with OPENER.open(url, timeout=60) as response:
        return json.load(response)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-preseeded-from-official", action="store_true",
                        help="Small JSON files were fetched separately from the same official revision")
    args = parser.parse_args()
    revision = read_json(f"{MIRROR}/api/models/{REPO}")["sha"]
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    for group in GROUPS:
        folder = f"{PREFIX}/{group}/checkpoint-60000"
        items = read_json(f"{MIRROR}/api/models/{REPO}/tree/{revision}/{folder}")
        items += read_json(f"{MIRROR}/api/models/{REPO}/tree/{revision}/{folder}/experiment_cfg")
        items = [x for x in items if x["type"] == "file" and (
            x["path"].endswith(".safetensors") or x["path"].endswith("/config.json")
            or x["path"].endswith("/model.safetensors.index.json")
            or x["path"].endswith("/experiment_cfg/metadata.json"))]
        destination = root / group
        destination.mkdir(exist_ok=True)

        def fetch(item):
            relative = item["path"][len(folder) + 1:]
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = item.get("lfs", {}).get("oid")
            url = f"{MIRROR}/{REPO}/resolve/{revision}/{item['path']}"
            if not target.exists() or target.stat().st_size != item["size"]:
                partial = target.with_suffix(target.suffix + ".partial")
                for attempt in range(10):
                    offset = partial.stat().st_size if partial.exists() else 0
                    headers = {"Range": f"bytes={offset}-"} if offset else {}
                    try:
                        with OPENER.open(urllib.request.Request(url, headers=headers), timeout=120) as response:
                            if offset and response.status != 206:
                                offset = 0
                            with partial.open("ab" if offset else "wb") as out:
                                for block in iter(lambda: response.read(8 << 20), b""):
                                    out.write(block)
                        if partial.stat().st_size != item["size"]:
                            raise IOError("Incomplete model file")
                        partial.replace(target)
                        break
                    except Exception as exc:
                        print(json.dumps(dict(file=relative, attempt=attempt, error=str(exc))), flush=True)
                        if attempt == 9:
                            raise
                        time.sleep(min(30, 2 ** attempt))
            digest = sha256(target)
            if expected and digest != expected:
                raise ValueError(f"SHA256 mismatch: {target}")
            if not expected:
                content = target.read_bytes()
                git_digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                if git_digest != item["oid"]:
                    raise ValueError(f"Official Git blob mismatch: {target}")
            preseeded = args.metadata_preseeded_from_official and not relative.endswith(".safetensors")
            row = dict(path=relative, size=target.stat().st_size, sha256=digest,
                       upstream_lfs_sha256=expected,
                       upstream_git_oid=item["oid"],
                       url=url.replace(MIRROR, "https://huggingface.co") if preseeded else url,
                       proxy_used=None if preseeded else False,
                       transfer="preseeded_official_metadata" if preseeded else "mirror_direct")
            print(json.dumps(dict(group=group, **row)), flush=True)
            return row

        with ThreadPoolExecutor(3) as executor:
            files = list(executor.map(fetch, items))
        manifest = dict(repo=REPO, revision=revision, checkpoint_prefix=folder,
                        group=group, mirror=MIRROR, weight_proxy_used=False, files=files)
        (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
