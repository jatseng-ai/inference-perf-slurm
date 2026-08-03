#!/usr/bin/env bash
# Build a transformers-4.x-loadable tokenizer directory for a model whose
# tokenizer_config.json declares a transformers-5.x class.
#
# Why this exists: GLM-5.1-FP8 ships tokenizer_class "TokenizersBackend" (a
# transformers v5 class) written by transformers 5.4.0, but the upstream
# inference-perf image pins transformers==4.57.6, which fails with:
#   ValueError: Tokenizer class TokenizersBackend does not exist or is not currently imported.
#
# The shim reuses the model's own tokenizer.json byte-for-byte and only swaps the
# loader class to PreTrainedTokenizerFast, so tokenization is identical -- which
# matters because inference-perf generates prompts of an exact token length.
set -euo pipefail

SRC="${1:?usage: make_tokenizer_shim.sh <model_dir> <shim_dir>}"
DST="${2:?usage: make_tokenizer_shim.sh <model_dir> <shim_dir>}"

if [[ ! -f "${SRC}/tokenizer.json" ]]; then
  echo "ERROR: ${SRC}/tokenizer.json not found; cannot build shim" >&2
  exit 1
fi

mkdir -p "$DST"
cp -f "${SRC}/tokenizer.json" "${DST}/tokenizer.json"

python3 - "$SRC" "$DST" <<'PY'
import json
import sys

src, dst = sys.argv[1], sys.argv[2]

try:
    with open(f"{src}/tokenizer_config.json") as fh:
        original = json.load(fh)
except FileNotFoundError:
    original = {}

# Carry over everything that affects encoding/decoding, drop the v5-only loader.
carry = (
    "eos_token", "bos_token", "pad_token", "unk_token", "sep_token", "cls_token",
    "mask_token", "additional_special_tokens", "model_max_length",
    "clean_up_tokenization_spaces", "padding_side", "truncation_side",
)
shim = {k: original[k] for k in carry if k in original}
shim["tokenizer_class"] = "PreTrainedTokenizerFast"

extra = original.get("extra_special_tokens")
if extra and "additional_special_tokens" not in shim:
    shim["additional_special_tokens"] = extra

with open(f"{dst}/tokenizer_config.json", "w") as fh:
    json.dump(shim, fh, indent=2)

print(f"wrote {dst}/tokenizer_config.json (tokenizer_class=PreTrainedTokenizerFast)")
PY

echo "Tokenizer shim ready: $DST"
