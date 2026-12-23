#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -e upstream || -L upstream ]]; then
   echo "The upstream path already exists. Refusing to overwrite it." >&2
   exit 2
fi
git clone https://github.com/safety-research/character-training-rl.git upstream
git -C upstream checkout --detach 781153fe6117d8cb9686a207b4e9e29f403290d1
cp -R local_ct experiments local_vllm.py test_local_vllm.py upstream/
cd upstream
git apply --check local_ct/local_sampling.patch
git apply local_ct/local_sampling.patch
for p in local_ct/diffs/*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done
/usr/bin/python3 -m local_ct.patch_isolation
printf '\n/cache/\n/runtime/\n/models/\n/outputs/\n' >>.git/info/exclude
echo 'Ready. See local_ct/RESTORE.ko.md for the environment and data setup.'
