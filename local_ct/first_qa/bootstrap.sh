#!/usr/bin/env bash
# Install missing code only. Inputs and private receipts stay under the runtime directory.
set -euo pipefail
umask 077
bash local_ct/extra_qa/bootstrap.sh
P=runtime/parallel-sft-sol/terra
for file in env.sh local_ct/{__init__,provider,luna_transport}.py src/{__init__,costs,keys}.py \
    qa-review/full_judge.py qa-review/expand/{fill,stages}.py;do
    mkdir -p "$P/$(dirname "$file")"
    if [[ ! -f "$P/$file" ]];then cp -n "local_ct/first_qa/overlay/$file" "$P/$file";fi
done
if [[ ! -e "$P/local_ct/luna_batch.py" ]];then cp -n local_ct/luna_batch.py "$P/local_ct/luna_batch.py";fi

