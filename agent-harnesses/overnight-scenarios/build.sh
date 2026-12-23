#!/bin/sh
# Builds the image "night-agent". Needs npm, Docker, and the certificate file of the machine's proxy as the first argument.
set -e
here=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
cp "$here/Dockerfile" "$build/"
cp "$1" "$build/ca-bundle.crt"
cd "$build"
npm pack --silent opencode-linux-x64@1.19.6 >/dev/null
tar xzf opencode-linux-x64-*.tgz && mv package/bin/opencode . && rm -r package opencode-linux-x64-*.tgz
mkdir opencode-packages && (cd opencode-packages && npm install --silent --no-audit --no-fund @opencode-ai/plugin@1.19.6)
docker build --network host --build-arg HTTPS_PROXY --build-arg HTTP_PROXY -t night-agent .
rm -r "$build"
