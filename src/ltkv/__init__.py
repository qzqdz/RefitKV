"""ltkv (EvoKV): Nullspace-Shielded Sparse-Page KV Evolution for Online Multi-Layer LoRA-TTT."""

from .backbone_introspect import (
    BackboneKVSpec,
    KVProducerSpec,
    compute_layer_rope_fp32,
    exact_rope_unwrap_fp32,
    exact_rope_wrap_fp32,
    introspect_backbone,
    spherical_knorm_vnorm_project,
)
from .evokv_core import (
    EvoKVManager,
    EvoKVPatchPlan,
    LayerPatchOperator,
    NullspaceShieldedLinear,
)
from .kv_evolution import (
    BlockActivityMask,
    IncrementalRankRKVPatcher,
    NullspaceKVInvarianceGuard,
    qknorm_spherical_project,
    rope_unwrap_fp32,
    rope_wrap_fp32,
)
from .triton_sparse_paged import (
    CompiledSparseGroup,
    FusedSparsePagedPatchEngine,
    SparsePagedKVPool,
)
from .public_baselines_and_exec import (
    InPlaceTTTRunner,
    LRAgentRunner,
    LRAgentSharedACache,
    evaluate_agentcl_python_completion,
    evaluate_lifelong_sqlite_query,
    extract_first_sql_statement,
    lragent_flash_lora_decode_step,
)

__all__ = [
    "BackboneKVSpec",
    "KVProducerSpec",
    "introspect_backbone",
    "compute_layer_rope_fp32",
    "exact_rope_unwrap_fp32",
    "exact_rope_wrap_fp32",
    "spherical_knorm_vnorm_project",
    "NullspaceShieldedLinear",
    "LayerPatchOperator",
    "EvoKVPatchPlan",
    "EvoKVManager",
    "CompiledSparseGroup",
    "SparsePagedKVPool",
    "FusedSparsePagedPatchEngine",
    "BlockActivityMask",
    "NullspaceKVInvarianceGuard",
    "IncrementalRankRKVPatcher",
    "rope_wrap_fp32",
    "rope_unwrap_fp32",
    "qknorm_spherical_project",
    "InPlaceTTTRunner",
    "LRAgentRunner",
    "LRAgentSharedACache",
    "lragent_flash_lora_decode_step",
    "evaluate_agentcl_python_completion",
    "evaluate_lifelong_sqlite_query",
    "extract_first_sql_statement",
]
