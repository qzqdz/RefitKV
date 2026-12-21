"""2026 SOTA Multi-LoRA / TTT Baselines (`In-Place TTT`, `LRAgent`) & Closed-Loop Public Benchmark Executors."""

from __future__ import annotations

import math
import os
import re
import signal
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .backbone_introspect import (
    BackboneKVSpec,
    compute_layer_rope_fp32,
    exact_rope_unwrap_fp32,
    exact_rope_wrap_fp32,
    spherical_knorm_vnorm_project,
)
from .evokv_core import EvoKVManager, NullspaceShieldedLinear


@dataclass
class LRAgentSharedACache:
    """Stores LRAgent's shared-A low-rank input projections Z_K = H_0 A_K^T, Z_V = H_0 A_V^T per KV layer."""

    z_k: Dict[int, torch.Tensor]  # cache_idx -> [1, T, r] float32/bfloat16
    z_v: Dict[int, torch.Tensor]  # cache_idx -> [1, T, r] float32/bfloat16


class InPlaceTTTRunner:
    """Implements In-Place Test-Time Training (Feng et al., ICLR 2026 Oral):
    Repurposes strictly `mlp.down_proj` across all decoder blocks as fast weights updated via
    Next-Token Prediction gradient steps while leaving Attention projections frozen and
    historical pre-update KV caches un-migrated (`past_key_values = base_session_kv`).
    """

    def __init__(
        self,
        model: nn.Module,
        spec: BackboneKVSpec,
        fast_rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        self.mgr = EvoKVManager(
            model=model,
            spec=spec,
            lora_rank=fast_rank,
            lora_alpha=alpha,
            shield_enabled=False,
            target_attn_projs=(),
            target_mlp_projs=("down_proj",),
        )
        self.mgr.calibrate_subspaces_and_wrap([], [], [])

    def step_fast_weights(
        self,
        slot_name: str,
        ttt_ids: torch.Tensor,
        steps: int = 6,
        lr: float = 2.5e-3,
        seed: int = 505,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> None:
        _ = self.mgr.run_online_lora_ttt_and_build_patch(
            slot_name=slot_name,
            ttt_input_ids=ttt_ids,
            ttt_loss_mask=loss_mask,
            steps=steps,
            lr=lr,
            use_wiener_cov=False,
            use_interlayer_coupling=False,
            inter_rank=0,
            seed=seed,
        )

    def unwrap(self) -> None:
        for (l_i, pname), wmod in self.mgr.wrapped_modules.items():
            blk = self.mgr.spec.decoder_layers[l_i]
            setattr(blk.mlp, pname, wmod.base_linear)


class LRAgentRunner:
    """Implements LRAgent (Jeon et al., ICML 2026):
    Multi-LoRA KV cache sharing via frozen Shared-A down-projections (`A_shared` fixed across updates,
    only `B` trained) + cached low-rank input states `Z = X_0 @ A_shared^T` reconstructed on top of
    Base KV states without cross-layer hidden-state drift compensation (`delta_h_l = 0`).
    """

    def __init__(
        self,
        model: nn.Module,
        spec: BackboneKVSpec,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        seed: int = 606,
    ) -> None:
        self.model = model
        self.spec = spec
        self.device = next(model.parameters()).device
        self.rank = lora_rank
        self.mgr = EvoKVManager(
            model=model,
            spec=spec,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            shield_enabled=False,
        )
        self.mgr.calibrate_subspaces_and_wrap([], [], [])
        self._rope_cache: Dict[Tuple[int, Optional[str]], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.pre_k_gain: Dict[int, torch.Tensor] = {}
        self.pre_v_gain: Dict[int, torch.Tensor] = {}

        # Initialize fixed Shared-A matrices once across all wrapped projections (frozen during TTT!)
        for idx, (_, w) in enumerate(self.mgr.wrapped_modules.items()):
            w.reset_ttt_slot(seed=seed + idx)
            w.ttt_A.requires_grad_(False)
            w.ttt_active = False

    def _get_rope(self, seq_len: int, head_dim: int, layer_type: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (head_dim, layer_type)
        cur = self._rope_cache.get(key, None)
        if cur is None or cur[0].shape[2] < seq_len:
            t_len = max(seq_len, 2048)
            cur = compute_layer_rope_fp32(self.spec.rotary_emb, t_len, head_dim, self.device, layer_type=layer_type)
            self._rope_cache[key] = cur
        return cur[0][:, :, :seq_len, :], cur[1][:, :, :seq_len, :]

    @torch.no_grad()
    def capture_shared_a_cache(self, prefix_ids: torch.Tensor) -> LRAgentSharedACache:
        """Captures Z_K = X_0 @ A_{K,shared}^T and Z_V = X_0 @ A_{V,shared}^T during Base prefill."""
        saved_slots = {k: dict(w.committed_slots) for k, w in self.mgr.wrapped_modules.items()}
        for w in self.mgr.wrapped_modules.values():
            w.committed_slots.clear()
            w.ttt_active = False

        z_k: Dict[int, torch.Tensor] = {}
        z_v: Dict[int, torch.Tensor] = {}
        hooks = []

        for kv_d in self.spec.kv_Specs:
            li = kv_d.decoder_idx
            ci = kv_d.cache_idx
            wk_mod = self.mgr.wrapped_modules.get((li, "k_proj"))
            wv_mod = self.mgr.wrapped_modules.get((li, "v_proj"))
            if wk_mod is None or wv_mod is None:
                continue

            def _mk_cap(c_i: int, kv_spec_d, wk_m: NullspaceShieldedLinear, wv_m: NullspaceShieldedLinear):
                def _hk(_mod, args):
                    x0 = args[0].detach().float()  # [1, T, d_model]
                    z_k[c_i] = (x0 @ wk_m.ttt_A.detach().float().transpose(0, 1)).to(torch.bfloat16)
                    z_v[c_i] = (x0 @ wv_m.ttt_A.detach().float().transpose(0, 1)).to(torch.bfloat16)
                    if c_i not in self.pre_k_gain:
                        if kv_spec_d.has_k_norm:
                            k_raw = (x0[0, 1:] @ wk_m.base_linear.weight.detach().float().transpose(0, 1)).view(
                                -1, kv_spec_d.n_kv_heads, kv_spec_d.head_dim
                            )
                            rms_k = torch.sqrt(k_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                            gk = (1.0 / rms_k).unsqueeze(-1).expand(kv_spec_d.n_kv_heads, kv_spec_d.head_dim).reshape(-1)
                            if kv_spec_d.k_norm_weight is not None:
                                gk = gk * kv_spec_d.k_norm_weight.to(self.device).float().repeat(kv_spec_d.n_kv_heads)
                            self.pre_k_gain[c_i] = gk
                        else:
                            self.pre_k_gain[c_i] = torch.ones(kv_spec_d.d_kv, device=self.device, dtype=torch.float32)

                        if kv_spec_d.has_v_norm:
                            v_raw = (x0[0, 1:] @ wv_m.base_linear.weight.detach().float().transpose(0, 1)).view(
                                -1, kv_spec_d.n_kv_heads, kv_spec_d.head_dim
                            )
                            rms_v = torch.sqrt(v_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                            gv = (1.0 / rms_v).unsqueeze(-1).expand(kv_spec_d.n_kv_heads, kv_spec_d.head_dim).reshape(-1)
                            self.pre_v_gain[c_i] = gv
                        else:
                            self.pre_v_gain[c_i] = torch.ones(kv_spec_d.d_kv, device=self.device, dtype=torch.float32)
                return _hk

            hooks.append(wk_mod.base_linear.register_forward_pre_hook(_mk_cap(ci, kv_d, wk_mod, wv_mod)))

        _ = self.model(input_ids=prefix_ids.to(self.device), use_cache=False)
        for h in hooks:
            h.remove()

        for k, w in self.mgr.wrapped_modules.items():
            w.committed_slots.update(saved_slots[k])

        return LRAgentSharedACache(z_k=z_k, z_v=z_v)

    def train_shared_a_ttt(
        self,
        slot_name: str,
        ttt_ids: torch.Tensor,
        steps: int = 6,
        lr: float = 2.5e-3,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Optimizes ONLY B matrices across all layers while keeping Shared-A frozen."""
        ids = ttt_ids.to(self.device)
        b_params = []
        for w in self.mgr.wrapped_modules.values():
            with torch.no_grad():
                w.ttt_B.zero_()
            w.ttt_A.requires_grad_(False)
            w.ttt_B.requires_grad_(True)
            w.ttt_active = True
            b_params.append(w.ttt_B)

        opt = torch.optim.AdamW(b_params, lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            if loss_mask is not None:
                m = loss_mask.to(self.device)[:, 1:].float()
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
                ).view_as(targets)
                loss = (per_tok * m).sum() / (m.sum() + 1e-6)
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b_params, 1.0)
            opt.step()

        for w in self.mgr.wrapped_modules.values():
            w.commit_ttt_slot(slot_name)

    @torch.no_grad()
    def reconstruct_kv_cache(
        self,
        base_kv: DynamicCache,
        shared_cache: LRAgentSharedACache,
        slot_name: str,
    ) -> DynamicCache:
        """Reconstructs KV cache from Base KV + Shared-A low-rank cache Z * B^T (intra-layer only, delta_h = 0)."""
        out = DynamicCache()
        T = int(base_kv.layers[0].keys.shape[2])

        for kv_d in self.spec.kv_Specs:
            ci = kv_d.cache_idx
            li = kv_d.decoder_idx
            k_src = base_kv.layers[ci].keys
            v_src = base_kv.layers[ci].values

            wk_mod = self.mgr.wrapped_modules.get((li, "k_proj"))
            wv_mod = self.mgr.wrapped_modules.get((li, "v_proj"))
            if wk_mod is None or wv_mod is None or slot_name not in wk_mod.committed_slots or ci not in shared_cache.z_k:
                out.update(k_src.clone(), v_src.clone(), ci)
                continue

            Bk, _ = wk_mod.committed_slots[slot_name]  # [d_kv, r] fp32
            Bv, _ = wv_mod.committed_slots[slot_name]  # [d_kv, r] fp32
            zk = shared_cache.z_k[ci][:, 1:T, :].float()  # [1, T-1, r]
            zv = shared_cache.z_v[ci][:, 1:T, :].float()

            cos_t, sin_t = self._get_rope(T, kv_d.head_dim, kv_d.layer_type)
            c_s, s_s = cos_t[:, :, 1:T, :], sin_t[:, :, 1:T, :]
            k_un = exact_rope_unwrap_fp32(k_src[:, :, 1:T, :], c_s, s_s).float()
            v_un = v_src[:, :, 1:T, :].float()

            gk = self.pre_k_gain.get(ci, torch.ones(kv_d.d_kv, device=self.device))
            gv = self.pre_v_gain.get(ci, torch.ones(kv_d.d_kv, device=self.device))

            dk = ((zk @ Bk.transpose(0, 1)) * gk.view(1, 1, -1)).view(1, T - 1, kv_d.n_kv_heads, kv_d.head_dim).transpose(1, 2)
            dv = ((zv @ Bv.transpose(0, 1)) * gv.view(1, 1, -1)).view(1, T - 1, kv_d.n_kv_heads, kv_d.head_dim).transpose(1, 2)

            kp = (k_un + dk).to(k_src.dtype)
            vp = (v_un + dv).to(v_src.dtype)
            kp, vp = spherical_knorm_vnorm_project(
                kp,
                vp,
                kv_d.has_k_norm,
                kv_d.k_norm_weight.to(self.device) if kv_d.k_norm_weight is not None else None,
                kv_d.has_v_norm,
                k_base=k_un,
                v_base=v_un,
            )

            k_new = k_src.clone()
            v_new = v_src.clone()
            k_new[:, :, 1:T, :] = exact_rope_wrap_fp32(kp, c_s, s_s)
            v_new[:, :, 1:T, :] = vp
            out.update(k_new, v_new, ci)

        return out

    def unwrap(self) -> None:
        for (l_i, pname), wmod in self.mgr.wrapped_modules.items():
            blk = self.spec.decoder_layers[l_i]
            parent = blk.self_attn if pname in EvoKVManager.TARGET_ATTN_PROJS else blk.mlp
            setattr(parent, pname, wmod.base_linear)


def lragent_flash_lora_decode_step(
    q: torch.Tensor,
    k_base: torch.Tensor,
    v_base: torch.Tensor,
    z_k: torch.Tensor,
    z_v: torch.Tensor,
    b_k: torch.Tensor,
    b_v: torch.Tensor,
) -> torch.Tensor:
    """Executes LRAgent's reordered Flash-LoRA-Attention decode step on [1, H_q, 1, D_h]:
    Scores combine Q K_base^T + (Q B_K) Z_K^T; output combines P V_base + (P Z_V) B_V^T.
    """
    bsz, n_q, _, d_h = q.shape
    n_kv = k_base.shape[1]
    T = k_base.shape[2]
    grp = max(1, n_q // n_kv)
    scale = 1.0 / math.sqrt(float(d_h))

    # Expand KV heads only logically via grouped reshape [1, n_kv, grp, 1, d_h]
    qg = q.view(bsz, n_kv, grp, 1, d_h)
    kb = k_base.unsqueeze(2)  # [1, n_kv, 1, T, d_h]
    vb = v_base.unsqueeze(2)

    # Low-rank score delta: (Q @ B_k) @ Z_k^T where b_k: [n_kv, d_h, r], z_k: [1, T, r]
    q_bk = torch.einsum("bngqd,ndr->bngqr", qg, b_k)  # [1, n_kv, grp, 1, r]
    lr_logits = torch.einsum("bngqr,btr->bngqt", q_bk, z_k)
    base_logits = torch.matmul(qg, kb.transpose(-1, -2))
    probs = F.softmax((base_logits + lr_logits) * scale, dim=-1, dtype=torch.float32).to(q.dtype)

    out_base = torch.matmul(probs, vb)  # [1, n_kv, grp, 1, d_h]
    p_zv = torch.einsum("bngqt,btr->bngqr", probs, z_v)
    out_lr = torch.einsum("bngqr,ndr->bngqd", p_zv, b_v)
    return (out_base + out_lr).view(bsz, n_q, 1, d_h)


# ---------------------------------------------------------------------------
# Closed-Loop Public Benchmark Executors (`AgentCL` Python & `LifelongAgentBench` SQLite)
# ---------------------------------------------------------------------------


def _extract_code_body(problem: str, raw_gen: str) -> str:
    """Cleans markdown fences and aligns indentation for Python function completion."""
    txt = raw_gen
    if "```" in txt:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL)
        if blocks:
            txt = blocks[0]
        else:
            txt = txt.split("```")[0]

    # Stop at unindented trailing assertions, main blocks, or subsequent prompt headers
    cleaned_lines: List[str] = []
    started = False
    def_match = re.findall(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", problem, flags=re.MULTILINE)
    target_fn = def_match[-1] if def_match else None

    if target_fn and f"def {target_fn}(" in txt:
        # Model emitted full function definition; strip everything before `def target_fn(`
        idx_def = txt.find(f"def {target_fn}(")
        after_def = txt[idx_def:].splitlines()[1:]
        txt = "\n".join(after_def)

    for ln in txt.splitlines():
        if not ln.strip():
            if started:
                cleaned_lines.append("")
            continue
        if started and not ln.startswith((" ", "\t")) and not ln.lstrip().startswith("#"):
            break
        if not ln.startswith((" ", "\t")):
            ln = "    " + ln
        started = True
        cleaned_lines.append(ln)

    return "\n".join(cleaned_lines) if cleaned_lines else "    pass"


def evaluate_agentcl_python_completion(
    problem: str,
    generated_text: str,
    test_code: str,
    timeout_sec: int = 2,
) -> bool:
    """Executes `problem + completion + test_code` under SIGALRM timeout for AgentCL `pass@1`."""
    import matplotlib.pyplot as plt

    body = _extract_code_body(problem, generated_text)
    full_src = problem.rstrip() + "\n" + body + "\n\n" + test_code

    def _alarm_handler(_s, _f):
        raise TimeoutError("AgentCL unit test timed out")

    ns: Dict[str, Any] = {}
    old_h = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(max(1, int(timeout_sec)))
    try:
        exec(compile(full_src, "<agentcl_eval>", "exec"), ns, ns)
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
        plt.close("all")


def _normalize_sql_rows(rows: Sequence[Sequence[Any]], ordered: bool) -> List[Tuple[Any, ...]]:
    normed: List[Tuple[Any, ...]] = []
    for r in rows:
        tup = []
        for val in r:
            if isinstance(val, float):
                tup.append(round(val, 4))
            elif isinstance(val, int):
                tup.append(round(float(val), 4))
            else:
                tup.append(str(val).strip() if val is not None else "NULL")
        normed.append(tuple(tup))
    if not ordered:
        normed.sort(key=lambda x: str(x))
    return normed


def extract_first_sql_statement(raw_text: str) -> str:
    txt = raw_text.strip()
    if "```" in txt:
        blocks = re.findall(r"```(?:sql)?\s*(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            txt = blocks[0].strip()
        else:
            txt = txt.replace("```sql", "").replace("```", "").strip()
    m = re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b.*?(?:;|$)", txt, flags=re.IGNORECASE | re.DOTALL)
    if m:
        stmt = m.group(0).strip()
        if not stmt.endswith(";"):
            stmt += ";"
        return stmt
    first_line = txt.splitlines()[0].strip() if txt else ""
    return first_line if first_line.endswith(";") else (first_line + ";" if first_line else "")


def evaluate_lifelong_sqlite_query(
    table_info: Dict[str, Any],
    generated_text: str,
    gold_sql: str,
) -> Tuple[bool, bool]:
    """Executes predicted SQL vs gold SQL on isolated in-memory SQLite tables (`LifelongAgentBench`).
    Returns `(syntax_valid, exact_exec_match)`.
    """
    pred_sql = extract_first_sql_statement(generated_text)
    if not pred_sql:
        return False, False

    def _run_on_fresh_db(sql_stmt: str) -> Tuple[bool, List[Tuple[Any, ...]]]:
        conn = sqlite3.connect(":memory:")
        try:
            tname = table_info["name"]
            cols_def = ", ".join(f'"{c["name"]}" {c["type"]}' for c in table_info["column_info_list"])
            conn.execute(f'CREATE TABLE "{tname}" ({cols_def})')
            ph = ", ".join("?" for _ in table_info["column_info_list"])
            conn.executemany(f'INSERT INTO "{tname}" VALUES ({ph})', table_info["row_list"])
            cur = conn.execute(sql_stmt)
            if sql_stmt.lstrip().upper().startswith("SELECT"):
                rows = [tuple(r) for r in cur.fetchall()]
            else:
                conn.commit()
                rows = [tuple(r) for r in conn.execute(f'SELECT * FROM "{tname}"').fetchall()]
            return True, rows
        except Exception:
            return False, []
        finally:
            conn.close()

    ok_gold, gold_rows = _run_on_fresh_db(gold_sql)
    if not ok_gold:
        return False, False
    ok_pred, pred_rows = _run_on_fresh_db(pred_sql)
    if not ok_pred:
        return False, False

    has_order_by = "ORDER BY" in gold_sql.upper()
    match = _normalize_sql_rows(pred_rows, has_order_by) == _normalize_sql_rows(gold_rows, has_order_by)
    return True, match
