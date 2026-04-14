# multimodal model demo

1. This demo shows how to deploy a multimodal model with RKNN + RKLLM. The vision encoder is exported to RKNN with `rknn-toolkit2`, and the language model is exported to RKLLM with `rkllm-toolkit`.
2. The current conversion flow in this directory is oriented to [InternVL3-1B](https://huggingface.co/OpenGVLab/InternVL3-1B). The InternVL3 vision export and RKLLM quantization dataset generation scripts are already included in this project.

## 1. Requirements

```bash
pip install -r requirements.txt
pip install rkllm-toolkit==1.2.x
pip install rknn-toolkit2>=2.3.2 -i https://mirrors.aliyun.com/pypi/simple
```

Related documents:

- [singlemodal_model_evaluate.md](singlemodal_model_evaluate.md): how to download, convert, and validate GSM8K, AIME24, and MATH-500 for `evaluate_text`
- [multimodal_model_evaluate.md](multimodal_model_evaluate.md): how to download, convert, and validate multimodal MMBench for `evaluate`

If you want to validate the exported RKLLM model with text-only benchmark
datasets, use the workflow in [singlemodal_model_evaluate.md](singlemodal_model_evaluate.md):

1. Download and convert a dataset under `data/llmdatasets/`.
2. Generate the evaluation JSON file under `data/`.
3. Run `evaluate_text` with the exported RKLLM model and the converted JSON file.

Typical validation command:

```bash
./evaluate_text  ../data/gsm8k_test_eval.json none none models/internvl3-1b_w8a8_rv1126b.rkllm 2048 2048 1
```

If you want to validate the multimodal pipeline with real image-question pairs,
use [multimodal_model_evaluate.md](multimodal_model_evaluate.md). That document covers MMBench download,
image extraction, dataset JSON generation, and the `evaluate` command.

## 2. Model Conversion

### 2.1 Export InternVL3 vision to ONNX

Use the generic exporter in `export/export_vision.py`:

```bash
cd examples/multimodal_model_demo
python export/export_vision.py \
  --path /path/to/InternVL3-1B \
  --model_name internvl3-1b \
  --batch_size 1 \
  --height 448 \
  --width 448
```

The default output file is:

```text
onnx/internvl3-1b_vision.onnx
```

This project also provides a dedicated InternVL3 exporter at `export/export_vision_internVL3.py`. If you want to inspect the InternVL3 vision structure and export logs in more detail, you can use that script instead.

### 2.2 Convert ONNX to RKNN

After the ONNX model is generated, convert it to RKNN with `export/export_vision_rknn.py`:

```bash
python export/export_vision_rknn.py \
  --path ./onnx/internvl3-1b_vision.onnx \
  --model_name internvl3-1b \
  --target-platform rv1126b \
  --batch_size 1 \
  --height 448 \
  --width 448
```

The output file will be generated under:

```text
rknn/internvl3-1b_vision_rv1126b.rknn
```

### 2.3 Generate InternVL3 quantization dataset

The InternVL3 dataset generation flow is implemented in:

```text
data/make_input_embeds_for_quantize_internvl3.py
```

Run:

```bash
python data/make_input_embeds_for_quantize_internvl3.py --path /path/to/InternVL3-1B
```

This generates:

- `data/inputs_internvl3.json`
- `data/inputs_embeds_internvl3/`

The source image-text samples are stored in:

- `data/datasets.json`
- `data/datasets/`

### 2.4 Export RKLLM

`export/export_rkllm.py` is still hardcoded to read `data/inputs.json` as its quantization dataset. Before exporting InternVL3, either modify the dataset path in the script or copy the generated InternVL3 dataset file:

```bash
cp data/inputs_internvl3.json data/inputs.json
```

Then export the RKLLM model:

```bash
python export/export_rkllm.py \
  --path /path/to/InternVL3-1B \
  --target-platform rv1126b \
  --num_npu_core 3 \
  --quantized_dtype w8a8 \
  --device cpu
```

With the current script logic, the output file will be:

```text
rkllm/internvl3-1b_w8a8_rv1126b.rkllm
```

## 3. C++ Demo

The `deploy` directory contains the board-side inference example. It demonstrates the full multimodal flow:

1. Encode the input image with the RKNN vision model.
2. Feed the image features to the RKLLM model.
3. Run multimodal generation on device.

For text-only benchmark validation with `evaluate_text`, see
[singlemodal_model_evaluate.md](singlemodal_model_evaluate.md). For multimodal benchmark validation with
`evaluate`, see `MMDATASET_DOWNLOAD_AND_TEST.md`.

### 3.1 Compile and Build

Compile with:

```bash
cd deploy
ARCH=aarch64 ./build-linux.sh
```

or:

```bash
cd deploy
./build-android.sh
```

`build-linux.sh` uses:

- `ARCH=armhf` or `ARCH=aarch64` to choose the target architecture
- `SDK_ROOT` to locate the Rockchip SDK
- optional `TOOLCHAIN_DIR`, `CC`, and `CXX` overrides

The Linux build script runs `cmake`, `make`, and `make install`, then generates:

- `install/demo_Linux_armhf/` when `ARCH=armhf`
- `install/demo_Linux_aarch64/` when `ARCH=aarch64`

The installed directory contains:

- `imgenc`: image encoder test tool
- `demo`: interactive multimodal demo
- `benchmark`: single-sample multimodal benchmark tool
- `evaluate`: dataset evaluation tool for multimodal or mixed datasets
- `evaluate_text`: dataset evaluation tool for text-only datasets
- `lib/`: runtime libraries
- `demo.jpg`: sample image

There is no separate `llm` executable in the current build output.

### 3.2 Push to Device

```bash
cd deploy
adb push ./install/demo_Linux_aarch64 /data
adb shell mkdir -p /data/models
adb push ../rknn/internvl3-1b_vision_rv1126b.rknn /data/models
adb push ../rkllm/internvl3-1b_w8a8_rv1126b.rkllm /data/models
```

### 3.3 Executable Usage

Enter the install directory on device:

```bash
adb shell
cd /data/demo_Linux_aarch64
export LD_LIBRARY_PATH=./lib
ln -s /data/models .
```

#### `imgenc`

Use `imgenc` to verify the RKNN vision encoder independently. It reads one image
and writes the encoded image embedding to `img_vec.bin`.

```bash
./imgenc models/internvl3-1b_vision_rv1126b.rknn demo.jpg 3
```

Arguments:

- `model_path`: RKNN vision model path
- `image_path`: input image path
- `core_num`: NPU core count

#### `demo`

Use `demo` for interactive multimodal chat on a single image.

```bash
./demo demo.jpg models/internvl3-1b_vision_rv1126b.rknn models/internvl3-1b_w8a8_rv1126b.rkllm 2048 4096 3
```

Optional image placeholder tokens can be passed after `rknn_core_num`:

```bash
./demo demo.jpg models/internvl3-1b_vision_rv1126b.rknn models/internvl3-1b_w8a8_rv1126b.rkllm 2048 4096 3 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>"
```

Arguments:

- `image_path`
- `encoder_model_path`
- `llm_model_path`
- `max_new_tokens`
- `max_context_len`
- `rknn_core_num`
- optional `img_start`, `img_end`, `img_content`

#### `benchmark`

Use `benchmark` to measure one multimodal request end to end. It reports model
load time, preprocessing time, vision encoding time, TTFT, decode time,
throughput, memory usage, and the final response.

```bash
./benchmark demo.jpg models/internvl3-1b_vision_rv1126b.rknn models/internvl3-1b_w8a8_rv1126b.rkllm "<image>What is in the image?" 256 4096 3
```

Arguments:

- `image_path`
- `encoder_model_path`
- `llm_model_path`
- `prompt`
- `max_new_tokens`
- `max_context_len`
- `rknn_core_num`
- optional `img_start`, `img_end`, `img_content`

#### `evaluate`

Use `evaluate` for multimodal dataset evaluation. It supports:

- multimodal datasets with local image files
- mixed datasets containing both text-only and image samples
- optional embedding cache reuse across repeated runs

For a real multimodal benchmark example, see [multimodal_model_evaluate.md](multimodal_model_evaluate.md).

Typical command:

```bash
./evaluate ../data/mmbench_validation_eval.json ../data/mmdatasets/mmbench/images/validation models/internvl3-1b_vision_rv1126b.rknn models/internvl3-1b_w8a8_rv1126b.rkllm 256 4096 3 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>" mmbench_results.json ./mmbench_embeds
```

If embeddings are already cached, the encoder can be skipped:

```bash
./evaluate ../data/mmbench_validation_eval.json none none models/internvl3-1b_w8a8_rv1126b.rkllm 256 4096 3 "<|vision_start|>" "<|vision_end|>" "<|image_pad|>" mmbench_results.json ./mmbench_embeds
```

Arguments:

- `dataset_json`
- `image_base_dir`
- `encoder_model`
- `llm_model`
- `max_new_tokens`
- `max_context_len`
- `rknn_core_num`
- optional `img_start`, `img_end`, `img_content`
- optional `output_json`
- optional `embed_cache_dir`

#### `evaluate_text`

Use `evaluate_text` for text-only benchmark datasets such as GSM8K, AIME24, and
MATH-500.

For dataset download and conversion, see [singlemodal_model_evaluate.md](singlemodal_model_evaluate.md).

```bash
./evaluate_text ../data/gsm8k_test_eval.json none none models/internvl3-1b_w8a8_rv1126b.rkllm 256 4096 1
```

`evaluate_text` shares the same backend as `evaluate`, but runs in text-only
mode, so:

- `image_base_dir` should be `none`
- `encoder_model` should be `none`
- `rknn_core_num` is ignored in text-only mode

### 3.4 Run Demo

```bash
./imgenc models/internvl3-1b_vision_rv1126b.rknn demo.jpg 3
./demo demo.jpg models/internvl3-1b_vision_rv1126b.rknn models/internvl3-1b_w8a8_rv1126b.rkllm 2048 4096 3
```

Note:

- `max_context_len` must be larger than `text-token-num + image-token-num + max_new_tokens`.
- `deploy/src/main.cpp` defaults `img_start`, `img_end`, and `img_content` to `<|vision_start|>`, `<|vision_end|>`, and `<|image_pad|>`. If your exported InternVL3 model requires different image placeholder tokens, pass them explicitly on the command line or adjust the defaults in `src/main.cpp`.

Multimodal example:

```text
user: <image>What is in the image?
robot: The image depicts an astronaut on the moon, enjoying a beer. The background shows the Earth and stars, creating a surreal and futuristic scene.
```

Pure text example:

```text
user: 把这句话翻译成英文: rv1126b是新一代高端处理器，具有高算力、低功耗、超强多媒体、丰富数据接口等特点
robot: The rv1126b is a new generation of high-end processors with high computational power, low power consumption, strong multimedia capabilities, and rich data interfaces.
```
