#!/usr/bin/env bash
# Copy this package to a build host and restore the pieces a plain sync removes.
#
#   sync.sh <ssh-target> <remote-dir> <remote-bloodspark-clone>
#
# The package root has to be its own checkout root: the compiler refuses a build
# cache that sits inside the checkout, and the enclosing home directory is one.
# A path dependency also has to be a real directory inside that checkout, so the
# bloodspark clone is mirrored in as `bloodspark/` on every sync.
set -euo pipefail

target="${1:?usage: sync.sh <ssh-target> <remote-dir> <remote-bloodspark-clone>}"
remote="${2:?usage: sync.sh <ssh-target> <remote-dir> <remote-bloodspark-clone>}"
clone="${3:?usage: sync.sh <ssh-target> <remote-dir> <remote-bloodspark-clone>}"

here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$remote")"

rsync -a --delete --exclude bloodspark --exclude .git --exclude '*.bspk' --exclude 'ref.*' --exclude 'blood.*' --exclude 'notre-t5-run' "$here/" "$target:$remote/"

{
  echo "set -e"
  echo "cd '$remote'"
  echo "mkdir -p .git"
  echo "printf 'Workspace {\\n    members: [\".\", \"bloodspark\"]\\n}\\n' > workspace.blood"
  echo "mkdir -p bloodspark"
  echo "rsync -a --delete --exclude .git --exclude workspace.blood --exclude package.lock '$clone/' bloodspark/"
  echo "export BLOOD_CACHE_DIR='$root/blood-cache'"
  echo "export BLOOD_PKG_CACHE='$root/blood-cache/pkg'"
  echo "export BLOOD_TOOLCHAIN=local"
  echo "export PATH='$root/blood-tc':\$PATH"
  echo "blood pkg lock > /dev/null"
} | ssh "$target" 'bash -s'
