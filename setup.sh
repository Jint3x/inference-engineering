#!/bin/sh
# Run once in every fresh clone: switches on the privacy check and sets the commit identity.
set -eu
cd "$(dirname "$0")"
git config core.hooksPath .githooks
git config user.name "Jint3x"
git config user.email "65330793+Jint3x@users.noreply.github.com"
# Cloud sessions sign commits with Claude's key, which does not belong to this identity.
git config commit.gpgsign false
git config tag.gpgsign false
echo "Privacy check is on. Commits are made as Jint3x."
