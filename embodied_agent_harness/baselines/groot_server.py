"""Serve an unmodified official RoboCasa GR00T N1.5 policy on localhost."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from .groot_client import actions_to_native, observation_to_groot


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    # Inference must remain fully local, including remote-code/tokenizer loading.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    source = Path(args.source_root).resolve()
    os.environ["HF_MODULES_CACHE"] = str(source.parent.parent / ".cache" / "groot_modules")
    sys.path.insert(0, str(source))
    import torch
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy

    checkpoint = Path(args.checkpoint).resolve()
    manifest_path = checkpoint / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for artifact in manifest["files"]:
        path = checkpoint / artifact["path"]
        if path.stat().st_size != artifact["size"] or file_sha256(path) != artifact["sha256"]:
            raise ValueError(f"Checkpoint artifact differs from verified download: {path}")
    config = json.loads((checkpoint / "config.json").read_text())
    if config["action_horizon"] != 16 or config["action_head_cfg"]["action_horizon"] != 16:
        raise ValueError("Unsupported GR00T checkpoint action horizon")
    data = DATA_CONFIG_MAP["panda_omron"]
    modalities = data.modality_config()
    if len(modalities["action"].delta_indices) != config["action_horizon"]:
        raise ValueError("Data configuration would recreate the pretrained action head")
    policy = Gr00tPolicy(model_path=str(checkpoint), embodiment_tag="new_embodiment",
                         modality_config=modalities, modality_transform=data.transform(),
                         denoising_steps=4, device="cuda")
    fingerprint = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((source / "gr00t").rglob("*"))
                   if p.is_file() and p.suffix in (".py", ".json", ".txt")}
    metadata = dict(model="GR00T N1.5", method="direct_groot_n15_posttrained",
                    checkpoint=str(checkpoint), revision=manifest["revision"],
                    checkpoint_prefix=manifest["checkpoint_prefix"], group=manifest["group"],
                    download_manifest=manifest,
                    checkpoint_files_verified=True,
                    download_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    conditioning="natural_language", action_horizon=16, n_action_steps=16,
                    denoising_steps=4, data_config="panda_omron", embodiment="new_embodiment",
                    conversion_protocol="robocasa_pandaomron_named_actions_v1",
                    inference_dtype="bfloat16", source_fingerprint=fingerprint,
                    adapter_fingerprint={name: file_sha256(Path(__file__).parent / name)
                                         for name in ("groot_server.py", "groot_client.py")},
                    torch_cpu_threads=torch.get_num_threads(),
                    source_provenance=json.loads((source / "source_provenance.json").read_text()),
                    runtime={name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "diffusers", "albumentations", "pydantic", "flash-attn")})
    print(json.dumps({"ready": True, "port": args.port, "checkpoint": str(checkpoint)}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, status=200):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path in ("/metadata", "/health"):
                self.reply(metadata if self.path == "/metadata" else {"ready": True})
            else:
                self.reply({"error": "Unknown endpoint"}, 404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(size))
                if self.path == "/reset":
                    seed = payload.get("seed")
                    if seed is not None:
                        random.seed(seed)
                        np.random.seed(seed)
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                    self.reply({"reset": True})
                elif self.path == "/action":
                    with np.load(io.BytesIO(base64.b64decode(payload["observation_npz"])),
                                 allow_pickle=False) as arrays:
                        observation = observation_to_groot(arrays, payload["instruction"])
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    action = policy.get_action(observation)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - started
                    self.reply({"actions": actions_to_native(action).tolist(),
                                "inference_seconds": seconds})
                else:
                    self.reply({"error": "Unknown endpoint"}, 404)
            except Exception as exc:
                traceback.print_exc()
                self.reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def log_message(self, format, *args):
            pass

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
