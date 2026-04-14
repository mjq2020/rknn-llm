# Dataset Download And Test

This document describes how to download, save, convert, and validate the
text-only evaluation datasets used by
`evaluate_text`.

## 1. Supported datasets

- GSM8K
- AIME24
- MATH-500

The scripts are located under:

```text
data/llmdatasets/
```

Main scripts:

- `convert_gsm8k.py`
- `convert_aime24.py`
- `convert_math500.py`

Each script supports:

- downloading from HuggingFace with `datasets`
- saving the raw split as a local Arrow stream file
- converting the Arrow file into the JSON format expected by `evaluate_text`

## 2. Dependency

Use either your existing Python environment or a temporary virtual environment.

```bash
pip install -r requirements.txt
```

## 3. Local file layout

Raw Arrow files are stored under:

```text
data/llmdatasets/
  gsm8k/
    train/data-00000-of-00001.arrow
    test/data-00000-of-00001.arrow
  aime24/
    test/data-00000-of-00001.arrow
  MATH-500/
    test/data-00000-of-00001.arrow
```

Converted JSON files are written to:

```text
data/
```

## 4. Download only

```bash
cd data/llmdatasets

python3 convert_gsm8k.py --split test --download-only
python3 convert_gsm8k.py --split train --download-only
python3 convert_aime24.py --download-only
python3 convert_math500.py --download-only
```

## 5. Download and convert

```bash
cd data/llmdatasets

python3 convert_gsm8k.py --split test --download
python3 convert_aime24.py --download
python3 convert_math500.py --download
```

Optional MATH-500 prompt enrichment:

```bash
python3 convert_math500.py --download --include-subject
```

## 6. Convert existing local Arrow files

```bash
cd data/llmdatasets

python3 convert_gsm8k.py --split test
python3 convert_aime24.py
python3 convert_math500.py
```

## 7. Validate converted JSON

Check sample count and JSON fields:

```bash
python3 - <<'PY'
import json
from pathlib import Path

paths = [
    Path("../gsm8k_test_eval.json"),
    Path("../aime24_eval.json"),
    Path("../math500_eval.json"),
]

for path in paths:
    data = json.loads(path.read_text(encoding="utf-8"))
    print(path.name, "count =", len(data))
    print(path.name, "keys  =", sorted(data[0].keys()))
    print(path.name, "target=", data[0]["target"])
    print(path.name, "input =", data[0]["input"][:120].replace("\n", " "))
    print()
PY
```

Expected JSON schema:

```json
[
  {
    "input": "Prompt text",
    "target": "Expected answer"
  }
]
```

## 8. Tested result in this workspace

The workflow was tested end-to-end in this workspace with a temporary virtual
environment and real HuggingFace downloads.

Observed conversion results:

- GSM8K test: 1319 samples, 0 skipped
- AIME24 test: 30 samples, 0 skipped
- MATH-500 test: 500 samples, 0 skipped

Raw Arrow files were successfully saved to:

- `data/llmdatasets/gsm8k/test/data-00000-of-00001.arrow`
- `data/llmdatasets/aime24/test/data-00000-of-00001.arrow`
- `data/llmdatasets/MATH-500/test/data-00000-of-00001.arrow`

## 9. evaluate_text example

After conversion:

```bash
./evaluate_text ../data/gsm8k_test_eval.json none none models/internvl3-1b_w8a8_rk3588.rkllm 2048 2048 1

```
