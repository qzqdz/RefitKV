# RefitKV

Official code and Triton kernel release for **RefitKV: In-Place KV Cache Patching for Online Multi-Layer LoRA Serving** (PVLDB Vol. 20 / VLDB 2027).

**Authors:** Yu Yan, Yinghan Shen\*, and Xuhui Jiang (DataArc Tech, Shenzhen, China) — \*Corresponding author (`shenyinghan@dataarctech.com`).

## Overview

RefitKV maintains a single PagedAttention KV pool across online multi-layer LoRA-TTT steps and specialist adapter swaps without full re-prefill or dual-pool decode attention reads:

1. **Prefix Certificate (`src/ltkv/evokv_core.py`, `src/ltkv/lean_patchkv.py`)**: Null-space projection and deadzone gating keep certified prefix pages bit-identical across commits and skip them during writeback.
2. **Cross-Layer KV Patch & Damped RMS Writeback (`src/ltkv/triton_sparse_paged.py`)**: Fused 64-bit sparse-page Triton kernels gather active pages, unwrap RoPE in FP32, apply batched rank-*R* patch factors from a load-time ridge map and compact drift witness, and scatter BF16 updates in place with zero-update-exact damped RMS rescaling.
3. **Dirty-Page Commit Window**: Checkpoints modified pages in GPU HBM or pinned host DRAM for bit-exact rollback and single-pool collapse on confirmation.

*(Note: some internal module and script identifiers retain the development codename `lean_patchkv` to keep import paths and reproducibility commands unchanged.)*

## Repository Layout

- `src/ltkv/`: Core library and Triton kernels (`lean_patchkv.py`, `evokv_core.py`, `triton_sparse_paged.py`, `triton_decode_baselines.py`, `backbone_introspect.py`, `frontier_scaleup.py`, `public_baselines_and_exec.py`, `kv_evolution.py`).
- `experiments/`: Evaluation runners for multi-model fidelity, component ablations, 8K/32K/128K live queues, composite swaps, and H100 scaling benchmarks (`run_lean_v2_*.py`, `run_h100_3small_models_systems.py`, `run_lragent_decode_supplement.py`, `run_evokv_vllm_slo_serving.py`).
- `scripts/`: Public benchmark bundle builder (`build_public_benchmarks.py`), table builders, and plotting scripts.
- `tests/`: Unit tests for introspection, patch operators, Triton kernels, and baselines.

## Installation & Quick Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
pytest -q
```

Tested with PyTorch 2.11 and Triton 3.6 on NVIDIA H100 (80 GB) GPUs.

## Reproduction Notes

- Public datasets (`APIGen-MT`, `ToolACE`, `GSM8K`, `2WikiMultihopQA`, and SQLite benchmarks) can be fetched and packaged via `scripts/build_public_benchmarks.py`.
- Model weights (`Qwen3`, `Ministral-3`, `Gemma-4`, `Llama-3.1`, `Qwen3.8`, `DeepSeek-V4-Flash`) are downloaded separately from their official releases under their respective licenses.
- De-identified enterprise/private agent logs (`OpenClaw` and internal bulletin traces) are **excluded** from this public repository for privacy. Runners that accept external JSONL traces take local paths via CLI flags or environment variables.
- For `scripts/plot_motivation_figure.py`, set `QWEN4B_GLOB` to your local `Qwen3-4B` safetensors glob pattern.

## Citation

```bibtex
@article{yan2027refitkv,
  title={RefitKV: In-Place KV Cache Patching for Online Multi-Layer LoRA Serving},
  author={Yan, Yu and Shen, Yinghan and Jiang, Xuhui},
  journal={Proceedings of the VLDB Endowment},
  volume={20},
  number={1},
  year={2027}
}
```

## License

MIT License (see `LICENSE`).
