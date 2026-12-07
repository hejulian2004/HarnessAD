# HarnessAD

Official supplementary code release for **HarnessAD: Improving Industrial Anomaly Detection and Reasoning with Harness Engineering**.

HarnessAD equips a frozen multimodal large language model (MLLM) with a **Detection Harness** (nine modular component slots, deterministic image-inspection tools, external AnomalyVFM / AnomalyDINO detectors, and confidence-guided online visual memory) and a **LangGraph Evolution Harness** (Trajectory Audit, parallel Component Maintenance, Independent Review, and Final Integration) that evolves natural-language harness instructions using only image-level binary discovery annotations.

## Repository Structure

```text
HarnessAD-code/
├── pyproject.toml
├── README.md
├── examples/
│   └── seal_inventory.py            # Seal image manifests with SHA-256 and pixel hashes
├── versions/                        # Default v1 initial versions for all 9 components
│   ├── catalog.json
│   └── authored/{system,skills,memory,decision,routing,execution,loop,context,tools}/v1.json
└── src/harnessad/
    ├── __main__.py                  # CLI entry point (`harnessad`)
    ├── Constraint.json              # Host constraints for the 4-stage Evolution Harness
    ├── configs/                     # Default API, network, transport, and cache configs
    ├── policies/
    │   ├── initial_components.json  # Default v1 component instructions
    │   └── paper/                   # Base host inspection contract and skills
    ├── prompt/                      # Detection, context, and visual-memory prompt templates
    ├── inspection/                  # Detection Agent runtime, tools, and submission contracts
    ├── models/                      # AnomalyDINO, AnomalyVFM backends, visual memory, and serving
    ├── orchestration/               # 4-stage LangGraph Evolution workflow
    ├── learning/                    # Nine-component policy versioning and authoring
    ├── assessment/                  # Image-level and pixel-level evaluation metrics
    ├── workflows/                   # Named experiment registration, evolve, evaluate, detect
    ├── execution/                   # Bounded concurrency and durable request scheduling
    ├── transport/                   # Responses streaming API client and context management
    └── core/                        # Shared utilities, manifest validation, and storage
```

Only the default `v1` initial versions of all nine Detection Harness components (`System`, `Skills`, `Memory`, `Decision`, `Routing`, `Execution`, `Loop`, `Context`, `Tools`) are packaged in this release.

## Installation

Python 3.10+ on Linux is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
harnessad --help
```

Set your MLLM Responses-API credentials via environment variables (or via an external `.env` file referenced by `env_file` in an experiment spec):

```bash
export HARNESSAD_API_KEY="YOUR_API_KEY"
export HARNESSAD_API_BASE_URL="https://YOUR_API_ENDPOINT/v1"
```

External detector inference requires a Python environment with PyTorch/timm and local frozen weights for:
- **AnomalyDINO**: frozen DINOv2 ViT-S/14 backbone (uses the run-local online normal visual memory bank initialized empty).
- **AnomalyVFM**: frozen leave-one-source-out (LOSO) checkpoint excluding the target source.

## Step 1: Prepare a Sealed Manifest

Create a JSON list of dataset items containing `id`, `image`, `source`, `category`, `object_id`, `split` (`train`/`development` for Evolution, `test` for Evaluation), binary `label` (`0` = normal, `1` = anomalous), and optional `mask` paths for pixel-level evaluation. Seal file and pixel hashes with:

```bash
python examples/seal_inventory.py raw_items.json manifest.json
```

## Step 2: Configure Detectors and Visual Memory

Create a detector configuration file (e.g., `detectors.json`):

```json
{
  "paper_memory": {
    "normal_confidence_threshold": "<NORMAL_CONFIDENCE_THRESHOLD>",
    "anomaly_mask_threshold": "<ANOMALY_MASK_THRESHOLD>",
    "role": "inference"
  },
  "assets": {
    "anomalydino_online": {
      "family": "anomalydino",
      "mode": "online",
      "python": "/path/to/detector-venv/bin/python",
      "backbone": "/path/to/dinov2_vits14.pth",
      "allowed_sources": ["<TARGET_SOURCE>"],
      "bank_format": "online_normal_references_v1"
    },
    "anomalyvfm_loso": {
      "family": "anomalyvfm",
      "mode": "online",
      "python": "/path/to/detector-venv/bin/python",
      "checkpoint": "/path/to/anomalyvfm_loso.pt",
      "allowed_sources": ["<TARGET_SOURCE>"],
      "provenance": {
        "excluded_source": "<TARGET_SOURCE>",
        "fold": "<LOSO_FOLD_NAME>"
      }
    }
  },
  "detector_thresholds": {
    "anomalydino_online": "<DINO_THRESHOLD>",
    "anomalyvfm_loso": "<VFM_THRESHOLD>"
  }
}
```

## Step 3: Run Harness Evolution (Training)

Create an evolution specification file `evolve.json`:

```json
{
  "workflow": "evolve",
  "dataset": "<DATASET_NAME>",
  "backbone": "<BACKBONE_NAME>",
  "manifest": "/path/to/discovery_manifest.json",
  "config": "/path/to/detectors.json",
  "network": {"max_inflight": "<MAX_INFLIGHT>", "max_queued": "<MAX_QUEUED>"}
}
```

Register and launch the Evolution run (starts from the default `v1` components in `versions/`). Evolution groups subclasses into cohorts (`subclasses_per_group`) and partitions each cohort into audit sub-groups (`audit_group_size`) for Trajectory Audit, Component Maintenance, Independent Review, and Final Integration:

```bash
harnessad experiment register --spec evolve.json
harnessad experiment run <TRAIN_EXPERIMENT_NAME>
```

Outputs are written to `output/train/<TRAIN_EXPERIMENT_NAME>/`, including per-group audit/review/commit receipts under `iterations/` and the exported evolved harness at `output/train/<TRAIN_EXPERIMENT_NAME>/final_policy.json`.

Supported backbones for `--backbone` / `"backbone"`: `deepseek`, `mimo`, `luna`, `qwen`.

## Step 4: Test and Evaluate

### Benchmark Evaluation (`evaluate`)

To evaluate an evolved harness on a benchmark (`visa-dr`, `sdd`, `dtd`, `wfdd`, or `mvtec-ad`) with fresh empty-initialized online visual memory and Evolution disabled, create `evaluate.json`:

```json
{
  "workflow": "evaluate",
  "dataset": "<BENCHMARK_NAME>",
  "backbone": "<BACKBONE_NAME>",
  "manifest": "/path/to/test_manifest.json",
  "config": "/path/to/detectors.json",
  "policy": "output/train/<TRAIN_EXPERIMENT_NAME>/final_policy.json"
}
```

For pixel-level localization benchmarks (`sdd`, `dtd`, `wfdd`, `mvtec-ad`), `pixel_threshold` defaults to `"quantile_99"` (per-image valid-region 99th-percentile quantile $\tau_{\mathrm{eval}} = q_{0.99}$ for $\mathrm{ACC}_{\mathrm{px}}$, alongside $K = 65{,}536$-bin macro-averaged pixel AUROC). Then register and run:

```bash
harnessad experiment register --spec evaluate.json
harnessad experiment run <EVAL_EXPERIMENT_NAME>
```

Evaluation writes image-level (Accuracy, Precision, Recall, F1, F2, Avg, native Image AUROC, raw heatmap-max Image AUROC, online AnomalyDINO Image AUROC, and unsupervised dual-detector empirical CDF fusion AUROC), pixel-level (macro-averaged AUROC, $\mathrm{ACC}_{\mathrm{px}}$), efficiency (mean/median/P90 turns, tools/image, crop/enhance rates, mean tokens), and true-positive spatial grounding (Box Hit, Center Pointing, Pixel Recall) metrics to `output/test/<EVAL_EXPERIMENT_NAME>/report.json`.

To run with unspecified runtime categories using the four category-directory tools (`describe_memory_object`, `list_memory_categories`, `read_memory_representatives`, `select_memory_category`), set `"online_reference_bank": {"category_protocol": "visual_v2"}` in `detectors.json`.

### Standalone Detection (`detect`)

To run Detection directly from the default `v1` components (or a specified `policy` / `component_versions`) without Evolution or benchmark scoring, set `"workflow": "detect"` in the spec:

```bash
harnessad experiment register --spec detect.json
harnessad experiment run <DETECT_EXPERIMENT_NAME>
```

Per-image predictions and trajectories are written to `output/test/<DETECT_EXPERIMENT_NAME>/result.json` and `episodes/`.

## Pause, Status, and Resume

Every registered experiment supports safe pausing at task boundaries and resumption from saved state:

```bash
harnessad experiment status <EXPERIMENT_NAME>
harnessad experiment pause <EXPERIMENT_NAME>
harnessad experiment resume <EXPERIMENT_NAME>
```

To re-initialize or inspect the default `v1` component catalog in a fresh directory:

```bash
harnessad policy init --normal-confidence-threshold <NORMAL_CONFIDENCE_THRESHOLD>
```
