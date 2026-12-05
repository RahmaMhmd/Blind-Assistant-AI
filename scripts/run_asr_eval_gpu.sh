#!/usr/bin/env bash
# run on a GPU machine with network access and the dvc remote
# converts each model once then evaluates it with the pre registered protocol
set -euo pipefail

TESTSET="${TESTSET:-egyptian_asr}"
CT2_ROOT="models/ct2"
MODELS=(
  "whisper-large-v3-turbo-fw|openai/whisper-large-v3-turbo|whisper-large-v3-turbo"
  "whisper-large-v3-arabic-fw|MightyStudent/whisper-large-v3-arabic|whisper-large-v3-arabic"
  "whisper-small-eg-fw|tawreck-hasaballah/whisper-small-eg|whisper-small-eg"
)

pip install -r requirements-eval.txt ctranslate2 dvc
dvc pull "data/eval/${TESTSET}.dvc"

for entry in "${MODELS[@]}"; do
  IFS='|' read -r config_name hub_id folder <<< "$entry"
  if [ ! -d "${CT2_ROOT}/${folder}" ]; then
    ct2-transformers-converter --model "$hub_id" --output_dir "${CT2_ROOT}/${folder}" \
      --quantization float16 --copy_files tokenizer.json preprocessor_config.json
  fi
  python -m scripts.asr_eval --model "$config_name" --testset "$TESTSET" --condition "${CONDITION:-stand-in broadcast speech}"
done

echo "done, copy reports/ and predictions/ back and fill HUMAN_STEPS_B.md"
