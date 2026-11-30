#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/cache"
revision=8ccc9b6f36199bec6961081d44eb72fb3f7353f3
base="https://huggingface.co/microsoft/deberta-v3-base/resolve/$revision"
fetch() {
    local name=$1
    if [[ ! -f "$name" ]]; then
        curl --fail --show-error --silent --location --retry 2 --connect-timeout 15 --max-time 360 "$base/$name?download=true&cachebust=$(date +%s)" -o "$name.part"
        mv "$name.part" "$name"
    fi
}
fetch config.json
fetch tokenizer_config.json
fetch spm.model
fetch pytorch_model.bin
sha256sum --check <<'HASHES'
691d48a2800b926a19e3051def466fc2cca4f59a15e42ce4a0cf7f1b380b5e33  pytorch_model.bin
c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd  spm.model
HASHES
