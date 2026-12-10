#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash tools/download_datasets.sh [all|modelnet_c|sonn_c]

Download ModelNet-C and/or ScanObjectNN-C (hardest split), including clean
streams and class names, into the project's data/ directory. Defaults to all.
Requires wget. Interrupted downloads can be resumed by running the command again.

Set HF_ENDPOINT to use another Hugging Face endpoint, for example:
  HF_ENDPOINT=https://hf-mirror.com bash tools/download_datasets.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$#" -gt 1 ]]; then
  usage >&2
  exit 1
fi

selection="${1:-all}"
case "${selection}" in
  all|modelnet_c|sonn_c) ;;
  *)
    echo "ERROR: unsupported dataset '${selection}'" >&2
    usage >&2
    exit 1
    ;;
esac

if ! command -v wget >/dev/null 2>&1; then
  echo "ERROR: wget is required to download the datasets." >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
endpoint="${HF_ENDPOINT:-https://huggingface.co}"
base_url="${endpoint%/}/datasets/auniquesun/Point-PRC/resolve/main/new-3ddg-benchmarks/xset/corruption"
corruptions=(add_global add_local dropout_global dropout_local rotate scale jitter)

download_file() {
  local relative_path="$1"
  local destination="${project_root}/data/${relative_path}"

  mkdir -p "$(dirname "${destination}")"
  echo "Downloading ${relative_path}"
  wget --continue --tries=3 --timeout=30 --show-progress \
    --output-document="${destination}" "${base_url}/${relative_path}"
}

download_dataset() {
  local dataset="$1"
  local stream_dir="${dataset}"
  local corruption
  local level

  download_file "${dataset}/shape_names.txt"
  if [[ "${dataset}" == "modelnet_c" ]]; then
    download_file "${dataset}/shape_names_openshape.txt"
  else
    stream_dir="${dataset}/hardest"
  fi

  download_file "${stream_dir}/clean.h5"
  for corruption in "${corruptions[@]}"; do
    for level in 0 1 2 3 4; do
      download_file "${stream_dir}/${corruption}_${level}.h5"
    done
  done
}

if [[ "${selection}" == "all" || "${selection}" == "modelnet_c" ]]; then
  download_dataset modelnet_c
fi

if [[ "${selection}" == "all" || "${selection}" == "sonn_c" ]]; then
  download_dataset sonn_c
fi

echo "Dataset download completed: ${project_root}/data"
