# Multimodal Dataset Download And Test

This document describes how to download, convert, and evaluate the multimodal
MMBench dataset with `deploy/evaluate`.

## 1. Dataset and script

The current multimodal evaluation dataset flow uses MMBench:

- dataset: `HuggingFaceM4/MMBench`
- script: `data/mmdatasets/mmbench/convert_mmbench.py`

The script downloads the selected split, stores a local JSONL copy, decodes the
images, and generates the evaluation JSON consumed by `deploy/evaluate`.

## 2. Dependency

```bash
pip install -r requirements.txt
```

## 3. Generated files

After download and conversion, the following files are created:

```text
data/mmdatasets/mmbench/
  mmbench_validation.jsonl
  images/
    validation/
      1.jpg
      2.jpg
      ...

data/
  mmbench_validation_eval.json
```

The generated JSON format is:

```json
[
  {
    "image": "123.jpg",
    "input": "Question and options",
    "target": "A"
  }
]
```

`deploy/evaluate` reads image filenames from the dataset JSON and resolves them
relative to the `image_base_dir` argument.

## 4. Download only

```bash
cd data/mmdatasets/mmbench
python3 convert_mmbench.py --split validation --download-only
```

## 5. Download and convert

```bash
cd data/mmdatasets/mmbench
python3 convert_mmbench.py --split validation --download
```

To run a small test subset first:

```bash
python3 convert_mmbench.py --split validation --download --num 16
```

## 6. Convert an existing local JSONL file

```bash
cd data/mmdatasets/mmbench
python3 convert_mmbench.py --split validation
```

## 7. Validate generated files

Check that the output JSON exists and that the decoded images are present:

```bash
python3 - <<'PY'
import json
from pathlib import Path

dataset = Path("data/mmbench_validation_eval.json")
image_dir = Path("data/mmdatasets/mmbench/images/validation")

data = json.loads(dataset.read_text(encoding="utf-8"))
print("samples =", len(data))
print("keys    =", sorted(data[0].keys()))
print("target  =", data[0]["target"])
print("image   =", data[0]["image"])
print("exists  =", (image_dir / data[0]["image"]).exists())
PY
```

## 8. Run multimodal evaluation

First build or prepare `deploy/evaluate`, and make sure you already exported:

- the RKNN vision model
- the RKLLM language model

Then run:

```bash
cd deploy
./evaluate \
  ../data/mmbench_validation_eval.json \
  ../data/mmdatasets/mmbench/images/validation \
  models/internvl3-1b_vision_rk3588.rknn \
  models/internvl3-1b_w8a8_rk3588.rkllm \
  256 \
  4096 \
  3 \
  "<|vision_start|>" \
  "<|vision_end|>" \
  "<|image_pad|>" \
  mmbench_results.json \
  ./mmbench_embeds
```

If embeddings are already cached, you can skip the encoder on later runs:

```bash
./evaluate \
  ../data/mmbench_validation_eval.json \
  none \
  none \
  models/internvl3-1b_w8a8_rk3588.rkllm \
  256 \
  4096 \
  3 \
  "<|vision_start|>" \
  "<|vision_end|>" \
  "<|image_pad|>" \
  mmbench_results.json \
  ./mmbench_embeds
```

## 9. Notes

- Use `validation` first. The `test` split typically has no public answers and is not suitable for normal accuracy validation.
- `evaluate` requires the image directory separately; the dataset JSON only stores image filenames.
- If you only want text-only benchmark validation, use [singlemodal_model_evaluate.md](singlemodal_model_evaluate.md) instead.
