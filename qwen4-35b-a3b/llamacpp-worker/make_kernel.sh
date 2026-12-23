#!/bin/sh
# Write the Kaggle script for part 1's GPU session: gpu-worker/worker.py, but with this branch and this queue.
#   ./make_kernel.sh OUTPUT_FOLDER
set -eu
cd "$(dirname "$0")"
mkdir -p "$1"
branch=$(git branch --show-current)
sed -e "s#^BRANCH = .*#BRANCH = \"$branch\"#" -e "s#gpu-worker/queue.txt#llamacpp-worker/queue.txt#" \
    ../gpu-worker/worker.py > "$1/worker.py"
cat > "$1/kernel-metadata.json" <<'JSON'
{
  "id": "jint3x/qwen4-p1-worker",
  "title": "qwen4-p1-worker",
  "code_file": "worker.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": ["jint3x/qwen4-llamacpp-build"],
  "model_sources": []
}
JSON
