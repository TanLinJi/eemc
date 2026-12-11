#!/usr/bin/env python3
"""Download EEMC backbone weights into paths relative to the project root."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess


OFFICIAL_ENDPOINT = "https://huggingface.co"
ULIP_TEXT = (
    "datasets/auniquesun/Point-PRC/resolve/main/pretrained-weights/ulip/image-text-encoder/slip_base_100ep.pt",
    "weights/ulip/slip_base_100ep.pt",
)
BACKBONE_WEIGHTS = {
    "ulip": [
        ULIP_TEXT,
        (
            "datasets/auniquesun/Point-PRC/resolve/main/pretrained-weights/ulip/point-encoder/pointbert_ulip1.pt",
            "weights/ulip/pointbert_ulip1.pt",
        ),
    ],
    "ulip2": [
        ULIP_TEXT,
        (
            "datasets/auniquesun/Point-PRC/resolve/main/pretrained-weights/ulip-2/point-encoder/pointbert_ulip2.pt",
            "weights/ulip/pointbert_ulip2.pt",
        ),
    ],
    "uni3d": [
        (
            "timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k/resolve/main/open_clip_pytorch_model.bin",
            "weights/uni3d/open_clip_pytorch_model/laion2b_s9b_b144k.bin",
        ),
        (
            "BAAI/Uni3D/resolve/main/modelzoo/uni3d-g/mnet40/model.pt",
            "weights/uni3d/modelnet40/model.pt",
        ),
        (
            "BAAI/Uni3D/resolve/main/modelzoo/uni3d-g/scanobjnn/model.pt",
            "weights/uni3d/scanobjnn/model.pt",
        ),
    ],
}
OPENSHAPE_WEIGHTS = {
    "vitg14": [
        (
            "OpenShape/openshape-pointbert-vitg14-rgb/resolve/main/model.pt",
            "weights/openshape/openshape-pointbert-vitg14-rgb/model.pt",
        ),
        (
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/resolve/main/open_clip_pytorch_model.bin",
            "weights/openshape/open_clip_pytorch_model/vit-bigG-14/laion2b_s39b_b160k.bin",
        ),
    ],
    "vitl14": [
        (
            "OpenShape/openshape-pointbert-vitl14-rgb/resolve/main/model.pt",
            "weights/openshape/openshape-pointbert-vitl14-rgb/model.pt",
        ),
        (
            "laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/main/open_clip_pytorch_model.bin",
            "weights/openshape/open_clip_pytorch_model/vit-l-14/laion2b_s32b_b82k.bin",
        ),
    ],
}


def build_downloads(backbone, openshape_variant):
    backbones = ("ulip", "ulip2", "openshape", "uni3d") if backbone == "all" else (backbone,)
    downloads = {}
    for name in backbones:
        if name == "openshape":
            variants = ("vitg14", "vitl14") if openshape_variant == "both" else (openshape_variant,)
            weights = [item for variant in variants for item in OPENSHAPE_WEIGHTS[variant]]
        else:
            weights = BACKBONE_WEIGHTS[name]
        for repository_path, destination in weights:
            # ULIP and ULIP-2 share the same text encoder; download it once.
            downloads[destination] = repository_path
    return list(downloads.items())


def download_file(repository_path, destination, endpoint):
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    for source in dict.fromkeys((endpoint, OFFICIAL_ENDPOINT)):
        url = f"{source}/{repository_path}"
        print(f"Trying: {url}", flush=True)
        # Always let wget check the remote size and resume partial files.
        # File existence alone does not mean an interrupted download is complete.
        result = subprocess.run(
            [
                "wget", "--continue", "--tries=3", "--timeout=30", "--show-progress",
                "--output-document", destination, url,
            ],
            check=False,
        )
        if result.returncode == 0:
            return
    raise SystemExit(f"Failed to download {destination}. Run the same command again to resume.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download EEMC backbone weights into the project's relative weights/ paths. Requires wget.",
        epilog="Set HF_ENDPOINT=https://hf-mirror.com to use a mirror, with fallback to huggingface.co.",
    )
    parser.add_argument(
        "backbone", nargs="?", default="all",
        choices=("all", "ulip", "ulip2", "openshape", "uni3d"),
        help="backbone to download (default: all)",
    )
    parser.add_argument(
        "--openshape-variant", choices=("vitg14", "vitl14", "both"), default="vitg14",
        help="OpenShape variant (default: vitg14, as used by the evaluation scripts)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list URLs and relative destination paths without downloading")
    return parser.parse_args()


def main():
    args = parse_args()
    downloads = build_downloads(args.backbone, args.openshape_variant)
    endpoint = (os.environ.get("HF_ENDPOINT") or OFFICIAL_ENDPOINT).rstrip("/")
    if args.dry_run:
        for destination, repository_path in downloads:
            print(f"{destination} <- {endpoint}/{repository_path}")
        return

    if shutil.which("wget") is None:
        raise SystemExit("wget is required to download the weights.")

    # Anchor relative output paths to the project, even when called elsewhere.
    os.chdir(Path(__file__).parent / "..")
    for index, (destination, repository_path) in enumerate(downloads, start=1):
        print(f"[{index}/{len(downloads)}] Downloading {destination}", flush=True)
        download_file(repository_path, destination, endpoint)
    print("Weights download completed under weights/.", flush=True)


if __name__ == "__main__":
    main()
