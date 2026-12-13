# EEMC

Entropy-Energy-Driven Multi-Cache Framework for robust zero-shot point cloud recognition.

![EEMC Architecture](assets/architecture.png)

## Overview

Recent 3D Vision-Language Foundation Models (3D VLFMs) have advanced open-vocabulary point cloud recognition, but their zero-shot recognition performance can still degrade substantially under distribution shifts. EEMC is a training-free point cloud test-time adaptation framework that integrates distribution constraints into online cache construction and inference.

EEMC keeps the 3D VLFM backbone frozen. During test-time inference, it selects reliable prototypes with prediction entropy and energy, maintains complementary positive and negative caches, constrains local-cache updates with textual and visual distributions, and fuses cache predictions with zero-shot predictions for final inference. The method does not require source data, target labels, backpropagation, or model parameter updates.

The current release supports four 3D VLFM backbones:

- ULIP
- ULIP-2
- OpenShape
- Uni3D

The current release evaluates four datasets:

- ModelNet
- ModelNet-C
- ScanObjectNN
- ScanObjectNN-C

## Method at a Glance

EEMC contains four online caches:

| Cache | Capacity | Role |
| --- | ---: | --- |
| Entropy cache | 3 per predicted class | Keeps globally reliable low-entropy prototypes. |
| Energy cache | 3 per predicted class | Keeps globally reliable low-energy prototypes and supports visual distribution estimation. |
| Local cache | 3 per predicted class | Keeps local patch-level prototypes constrained by visual-textual distribution quality. |
| Negative cache | 6 per predicted class | Stores uncertain samples to suppress confusing classes. |

The released setting uses the fixed final-score composition:

~~~text
logits = zero_shot_logits
       + 4.0  * entropy_cache_logits
       + 3.5  * local_cache_logits
       - 0.14 * negative_cache_logits
~~~

The textual distribution term is weighted by 0.15 when computing the joint distribution quality used for local-cache updates. Positive-cache affinity sharpness is set to 3.0, and negative-cache affinity sharpness is set to 1.0.

## Reproduction

All commands below should be executed from the project root.

Recommended workflow:

~~~bash
conda env create -f environment.yml
conda activate eemc

# Prepare datasets under data/.
# Prepare pre-trained backbone weights under weights/.

bash scripts/run_eemc_all.sh 0
~~~

Here 0 is the physical GPU index. The released scripts use relative paths and write outputs to <code>results/</code>.

### 1. Environment

The recommended environment name is <code>eemc</code>:

~~~bash
conda env create -f environment.yml
conda activate eemc
~~~

If Conda has already created <code>eemc</code> but the pip dependency installation failed, resume installation in the existing environment:

~~~bash
conda activate eemc
python -m pip install -r requirements.txt --timeout 120 --retries 10 --resume-retries 30
~~~

These options allow longer network waits and more attempts to resume interrupted downloads. Packages already downloaded successfully can be reused from pip's cache. Open3D is not required by the current evaluation code.

If you already have a compatible Conda environment, you can install the pip package list manually:

~~~bash
conda create -n eemc python=3.9 -y
conda activate eemc
python -m pip install -r requirements.txt --timeout 120 --retries 10 --resume-retries 30
~~~

Main runtime versions used by the released experiments include:

- Python 3.9
- PyTorch 1.12.0
- CUDA 11.6
- torchvision 0.13.0
- timm 0.9.16
- open-clip-torch 2.24.0

### 2. Datasets

EEMC uses ModelNet, ModelNet-C, ScanObjectNN, and ScanObjectNN-C. The clean splits are stored together with their corrupted counterparts:

- ModelNet: <code>data/modelnet_c/clean.h5</code>
- ScanObjectNN: <code>data/sonn_c/hardest/clean.h5</code>

Download the datasets from the official benchmark repositories and place them under <code>data/</code>:

| Dataset | Link | Local path |
| --- | --- | --- |
| ModelNet / ModelNet-C | [Point-PRC modelnet_c](https://huggingface.co/datasets/auniquesun/Point-PRC/tree/main/new-3ddg-benchmarks/xset/corruption/modelnet_c) | <code>data/modelnet_c/</code> |
| ScanObjectNN / ScanObjectNN-C | [Point-PRC sonn_c](https://huggingface.co/datasets/auniquesun/Point-PRC/tree/main/new-3ddg-benchmarks/xset/corruption/sonn_c) | <code>data/sonn_c/</code> |

The expected dataset layout is:

~~~text
EEMC/
  data/
    modelnet_c/
      shape_names.txt
      shape_names_openshape.txt
      clean.h5
      add_global_0.h5
      add_global_1.h5
      ...
      scale_4.h5
    sonn_c/
      shape_names.txt
      hardest/
        clean.h5
        add_global_0.h5
        add_global_1.h5
        ...
        scale_4.h5
~~~

ModelNet-C and ScanObjectNN-C contain seven corruption families:

~~~text
add_global, add_local, dropout_global, dropout_local, rotate, scale, jitter
~~~

Each corruption family has five severity levels, indexed from 0 to 4. The full corrupted evaluation therefore contains 35 streams. In this release, ScanObjectNN and ScanObjectNN-C use the hardest split.

Alternatively, use the [dataset download script](tools/download_datasets.sh) to download both benchmarks (approximately 3.2 GB) directly into the layout above. The script requires <code>bash</code> and <code>wget</code> and supports resuming interrupted downloads by running the same command again.

~~~bash
# Download both datasets, including clean streams and class names.
bash tools/download_datasets.sh

# Download only one dataset.
bash tools/download_datasets.sh modelnet_c
bash tools/download_datasets.sh sonn_c

# Use a Hugging Face mirror if needed.
HF_ENDPOINT=https://hf-mirror.com bash tools/download_datasets.sh
~~~

### 3. Pre-Trained Weights

Place all backbone weights under <code>weights/</code>. The default paths used by the scripts are:

| Backbone | Required files |
| --- | --- |
| ULIP | <code>weights/ulip/slip_base_100ep.pt</code>, <code>weights/ulip/pointbert_ulip1.pt</code> |
| ULIP-2 | <code>weights/ulip/slip_base_100ep.pt</code>, <code>weights/ulip/pointbert_ulip2.pt</code> |
| OpenShape | <code>weights/openshape/open_clip_pytorch_model/vit-bigG-14/laion2b_s39b_b160k.bin</code>, <code>weights/openshape/openshape-pointbert-vitg14-rgb/model.pt</code> |
| Uni3D | <code>weights/uni3d/open_clip_pytorch_model/laion2b_s9b_b144k.bin</code>, <code>weights/uni3d/modelnet40/model.pt</code>, <code>weights/uni3d/scanobjnn/model.pt</code> |

Official sources:

- [ULIP weights](https://huggingface.co/datasets/auniquesun/Point-PRC/tree/main/pretrained-weights/ulip)
- [ULIP-2 weights](https://huggingface.co/datasets/auniquesun/Point-PRC/tree/main/pretrained-weights/ulip-2)
- [OpenShape pointbert-vitg14-rgb](https://huggingface.co/OpenShape/openshape-pointbert-vitg14-rgb)
- [CLIP ViT-bigG-14 text encoder](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)
- [Uni3D model zoo](https://huggingface.co/BAAI/Uni3D/tree/main/modelzoo/uni3d-g)
- [EVA02 text encoder for Uni3D](https://huggingface.co/timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k)

Use the unified [weight download script](tools/download_weights.py) for all four backbones. It requires Python 3 and <code>wget</code>, supports resuming interrupted downloads, and saves every file directly to the relative <code>weights/</code> paths listed above. These paths are anchored to the project root, even when the script is called from another directory.

~~~bash
# Download all weights required by the default evaluation settings (about 28.5 GB).
python3 tools/download_weights.py

# Download weights for one backbone only.
python3 tools/download_weights.py ulip
python3 tools/download_weights.py ulip2
python3 tools/download_weights.py openshape
python3 tools/download_weights.py uni3d

# Inspect source URLs and relative destination paths without downloading.
python3 tools/download_weights.py --dry-run

# Use a Hugging Face mirror, with fallback to the official endpoint.
HF_ENDPOINT=https://hf-mirror.com python3 tools/download_weights.py

# Optional: download the alternative OpenShape ViT-L/14 variant.
python3 tools/download_weights.py openshape --openshape-variant vitl14
~~~

The default OpenShape variant is <code>vitg14</code>. ULIP and ULIP-2 share one SLIP text encoder. Uni3D downloads the text encoder and the ModelNet40/ScanObjectNN checkpoints used by this release.

### 4. Text Prompts and Optional LLM Configuration

The default EEMC setting uses handcrafted prompts for zero-shot inference and cached LLM-enhanced class descriptions for textual distribution modeling. The cached prompt files are expected under <code>llm/</code>:

~~~text
llm/
  modelnet_c_deepseek_deepseek-v4-pro_multiview_2d3d_10_prompts.json
  sonn_c_deepseek_deepseek-v4-pro_multiview_2d3d_10_prompts.json
~~~

If these JSON files already exist, no API key is required for normal reproduction.

Only when regenerating LLM prompts, create a <code>.env</code> file in the project root:

~~~text
LLM_API_KEY=sk-xxx
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-v4-pro
LLM_API_BASE_URL=https://api.deepseek.com/chat/completions
LLM_TEMPERATURE=0.3
~~~

Then run <code>python -m eemc.run</code> with <code>--force-regenerate-prompts</code> or a custom prompt-cache setting. The code loads <code>.env</code> through <code>python-dotenv</code>.

### 5. Running EEMC

Run one backbone on one dataset:

~~~bash
bash scripts/run_eemc.sh BACKBONE DATASET [SEVERITY] [GPU]
~~~

Arguments:

| Argument | Values | Meaning |
| --- | --- | --- |
| <code>BACKBONE</code> | <code>ulip</code>, <code>ulip2</code>, <code>openshape</code>, <code>uni3d</code> | 3D VLFM backbone. |
| <code>DATASET</code> | <code>modelnet</code>, <code>scanobjnn</code>, <code>modelnet_c</code>, <code>scanobjnn_c</code> | Evaluation dataset. |
| <code>SEVERITY</code> | <code>0</code>, <code>1</code>, <code>2</code>, <code>3</code>, <code>4</code>, <code>all</code> | Optional; only valid for corrupted datasets. |
| <code>GPU</code> | integer GPU id | Physical GPU index. Defaults to <code>EEMC_GPU</code> if set, otherwise 0. |

To select a GPU for a clean dataset, pass an empty string in the <code>SEVERITY</code> position.

Examples:

~~~bash
# Clean ModelNet with ULIP.
bash scripts/run_eemc.sh ulip modelnet

# Clean ScanObjectNN hardest split with OpenShape on GPU 1.
bash scripts/run_eemc.sh openshape scanobjnn "" 1

# ModelNet-C full all35 evaluation with ULIP-2.
bash scripts/run_eemc.sh ulip2 modelnet_c

# ScanObjectNN-C full all35 evaluation with Uni3D.
bash scripts/run_eemc.sh uni3d scanobjnn_c all 0

# ModelNet-C severity level 2 only on the default GPU.
bash scripts/run_eemc.sh ulip modelnet_c 2

# ScanObjectNN-C severity level 2 only on GPU 1.
bash scripts/run_eemc.sh ulip scanobjnn_c 2 1
~~~

For corrupted datasets, omitting <code>SEVERITY</code> or passing <code>all</code> runs all 35 streams. Passing a severity level runs all seven corruption families at that level. The released entry does not take an individual corruption name as an argument.

Run multiple backbones and datasets:

~~~bash
bash scripts/run_eemc_all.sh [GPU] [BACKBONES] [DATASETS]
~~~

Examples:

~~~bash
# Run all four backbones on all four datasets.
bash scripts/run_eemc_all.sh 0

# Run ULIP and ULIP-2 on ModelNet-C and ScanObjectNN-C.
bash scripts/run_eemc_all.sh 0 ulip,ulip2 modelnet_c,scanobjnn_c

# Use the GPU id from an environment variable.
EEMC_GPU=1 bash scripts/run_eemc_all.sh
~~~

The batch script runs each selected backbone-dataset pair sequentially. Corrupted datasets use the full all35 protocol by default.

Interactive terminals display a persistent English overview that refreshes in place and remains visible after the run. It shows preparation, cache construction, evaluation progress, cumulative Top-1 accuracy, elapsed time, and the current evaluation's ETA. <code>Overall</code> counts completed evaluation streams: 7 for one corruption severity, 35 for all five severities, or 1 for clean data. The all35 view uses corruption rows and S0-S4 columns, with details for the active stream below the table. Cache progress counts processed samples against the available sample limit; this phase may finish early when the caches are full. Redirected terminal output uses plain-text progress checkpoints.

### 6. Outputs

Each run writes results under:

~~~text
results/<backbone>_<dataset_token>/
  result.csv
  run.log
~~~

For example:

~~~text
results/ulip_modelnet_clean/result.csv
results/ulip2_modelnetc/result.csv
results/openshape_scanobjnnc_hardest/result.csv
~~~

<code>result.csv</code> contains one row per evaluated stream:

| Field | Meaning |
| --- | --- |
| <code>dataset</code> | Internal dataset loader name, such as <code>modelnet_c</code> or <code>sonn_c</code>. |
| <code>corruption</code> | Corruption family, or <code>clean</code> for clean data. |
| <code>cor_type</code> | Concrete HDF5 stream name, such as <code>add_global_2</code> or <code>clean</code>. The severity is encoded here. |
| <code>backbone</code> | Display name of the evaluated backbone. |
| <code>acc</code> | Top-1 accuracy in percent. |
| <code>status</code> | <code>done</code>, <code>missing_file</code>, or <code>failed</code>. |

No aggregate rows are written. For the all35 protocol, the CSV stores the 35 concrete corruption streams separately.

### 7. Quick Checks

Check the command-line interface:

~~~bash
python -m eemc.run --help
~~~

Run the lightweight release tests:

~~~bash
python -m unittest tests/test_release_protocols.py -v
~~~

## Citation

The citation entry will be added after publication.

## Acknowledgements

This project builds on public resources from ULIP, OpenShape, Uni3D, OpenCLIP/CLIP, and the public point-cloud robustness benchmarks used by these backbones.
