"""EvoKV: Causal Nullspace Page Shielding & Coupled Spherical Rank-R Page Patching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .backbone_introspect import (
    BackboneKVSpec,
    KVProducerSpec,
    compute_layer_rope_fp32,
    exact_rope_unwrap_fp32,
    exact_rope_wrap_fp32,
    spherical_knorm_vnorm_project,
)
from .kv_evolution import BlockActivityMask


def _safe_cpu_svd(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM120- and ARM64-OpenBLAS-safe float32 SVD executed on CPU via QR-iteration driver."""
    clean = torch.nan_to_num(mat.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        return torch.linalg.svd(clean, full_matrices=False, driver="gesvd")
    except (TypeError, RuntimeError):
        return torch.linalg.svd(clean, full_matrices=False)


@torch.jit.script
def _fused_shielded_lora_infer(
    x: torch.Tensor,
    A_t: torch.Tensor,
    B_t: torch.Tensor,
    v_core: Optional[torch.Tensor],
    shield_enabled: bool,
    deadzone_tol: float,
) -> torch.Tensor:
    delta = (x @ A_t) @ B_t
    if shield_enabled and v_core is not None and deadzone_tol > 0.0:
        xf = x.float()
        proj_sq = (xf @ v_core).square().sum(dim=-1, keepdim=True)
        norm_sq = xf.square().sum(dim=-1, keepdim=True) + 1e-12
        rem = torch.clamp(1.0 - proj_sq / norm_sq, min=0.0)
        rho = torch.where(rem > 0.0, torch.sqrt(torch.clamp(rem, min=1e-12)), torch.zeros_like(rem))
        gate = torch.clamp((rho - deadzone_tol) / 0.025, min=0.0, max=1.0).to(x.dtype)
        delta = delta * gate
    return delta


class NullspaceShieldedLinear(nn.Module):
    """Wraps a frozen nn.Linear with cumulative nullspace-shielded LoRA updates:
       y = W_0 x + g(x) * (((x @ P_perp) @ A^T) @ B^T),  where P_perp = I - V_core V_core^T.
    Supports online LoRA-TTT gradient steps, instant capsule injection, and surgical slot excision.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        v_core: Optional[torch.Tensor],
        rank: int = 8,
        alpha: float = 16.0,
        shield_enabled: bool = True,
        deadzone_tol: float = 0.065,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scale = alpha / float(max(rank, 1))
        self.shield_enabled = shield_enabled
        self.weight_proj_enabled = True
        self.deadzone_tol = deadzone_tol

        dev = base_linear.weight.device

        if v_core is not None:
            vc_g = v_core.detach().to(device=dev, dtype=torch.float32)
            r_c = vc_g.shape[1]
            eye_r = torch.eye(r_c, device=dev, dtype=torch.float32)
            if r_c > 0 and float((vc_g.transpose(0, 1) @ vc_g - eye_r).abs().max().item()) < 5e-4:
                self.register_buffer("v_core", vc_g.contiguous())
            else:
                q_c, _ = torch.linalg.qr(vc_g.cpu(), mode="reduced")
                self.register_buffer("v_core", q_c.to(device=dev, dtype=torch.float32).contiguous())
        else:
            self.register_buffer("v_core", None)

        self.committed_slots: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._infer_cache_key: Optional[Tuple[Any, ...]] = None
        self._infer_A_t: Optional[torch.Tensor] = None
        self._infer_B_t: Optional[torch.Tensor] = None

        self.ttt_A = nn.Parameter(torch.randn(rank, self.in_features, device=dev, dtype=torch.float32) * 0.02)
        self.ttt_B = nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32))
        self.ttt_active: bool = False

    def project_rows_nullspace(self, A_mat: torch.Tensor) -> torch.Tensor:
        if not self.shield_enabled or not self.weight_proj_enabled or self.v_core is None:
            return A_mat
        vc = self.v_core
        return A_mat - (A_mat @ vc) @ vc.transpose(0, 1)

    def reset_ttt_slot(self, seed: int = 0) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.randn((self.rank, self.in_features), generator=gen, dtype=torch.float32).to(self.ttt_A.device) * 0.02
        with torch.no_grad():
            self.ttt_A.copy_(self.project_rows_nullspace(a_init))
            self.ttt_B.zero_()
        self.ttt_active = True

    @torch.no_grad()
    def commit_ttt_slot(self, slot_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        A_eff = self.project_rows_nullspace(self.ttt_A.detach())
        B_eff = self.ttt_B.detach() * self.scale
        self.committed_slots[slot_name] = (B_eff.clone(), A_eff.clone())
        self.ttt_B.zero_()
        self.ttt_active = False
        return B_eff, A_eff

    @torch.no_grad()
    def inject_capsule(self, slot_name: str, B_cap: torch.Tensor, A_cap: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.base_linear.weight.device
        A_eff = self.project_rows_nullspace(A_cap.to(device=dev, dtype=torch.float32))
        B_eff = B_cap.to(device=dev, dtype=torch.float32)
        self.committed_slots[slot_name] = (B_eff, A_eff)
        return B_eff, A_eff

    @torch.no_grad()
    def excise_capsule(self, slot_name: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if slot_name not in self.committed_slots:
            return None
        B_eff, A_eff = self.committed_slots.pop(slot_name)
        return -B_eff, A_eff

    @torch.no_grad()
    def effective_weight_fp32(self, exclude_slot: Optional[str] = None) -> torch.Tensor:
        w = self.base_linear.weight.detach().float()
        for name, (B_s, A_s) in self.committed_slots.items():
            if name == exclude_slot:
                continue
            w = w + (B_s @ A_s)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if not self.ttt_active and not self.committed_slots:
            return out

        if not self.ttt_active and not torch.is_grad_enabled() and self.committed_slots:
            ck = (
                x.dtype,
                tuple((k, b.data_ptr(), a.data_ptr(), int(b._version), int(a._version)) for k, (b, a) in self.committed_slots.items()),
            )
            if self._infer_cache_key != ck or self._infer_A_t is None or self._infer_B_t is None:
                vals = list(self.committed_slots.values())
                self._infer_A_t = torch.cat([a.transpose(0, 1) for _, a in vals], dim=1).to(device=x.device, dtype=x.dtype).contiguous()
                self._infer_B_t = torch.cat([b.transpose(0, 1) for b, _ in vals], dim=0).to(device=x.device, dtype=x.dtype).contiguous()
                self._infer_cache_key = ck
            return out + _fused_shielded_lora_infer(
                x, self._infer_A_t, self._infer_B_t, self.v_core, self.shield_enabled, self.deadzone_tol
            )

        xf = None
        delta_total = None

        if self.committed_slots:
            xf = x.float()
            for B_s, A_s in self.committed_slots.values():
                d = (xf @ A_s.transpose(0, 1)) @ B_s.transpose(0, 1)
                delta_total = d if delta_total is None else (delta_total + d)

        if self.ttt_active:
            if xf is None:
                xf = x.float()
            A_eff = self.project_rows_nullspace(self.ttt_A)
            d_ttt = ((xf @ A_eff.transpose(0, 1)) @ self.ttt_B.transpose(0, 1)) * self.scale
            delta_total = d_ttt if delta_total is None else (delta_total + d_ttt)

        if delta_total is not None:
            if self.shield_enabled and self.v_core is not None and self.deadzone_tol > 0.0:
                with torch.no_grad():
                    xf_d = xf.detach()
                    proj_norm_sq = (xf_d @ self.v_core).pow(2).sum(dim=-1, keepdim=True)
                    x_norm_sq = xf_d.pow(2).sum(dim=-1, keepdim=True) + 1e-12
                    rem = torch.clamp(1.0 - proj_norm_sq / x_norm_sq, min=0.0)
                    rho = torch.where(rem > 0.0, torch.sqrt(torch.clamp(rem, min=1e-12)), torch.zeros_like(rem))
                    gate = torch.clamp((rho - self.deadzone_tol) / 0.025, min=0.0, max=1.0)
                delta_total = delta_total * gate
            out = out + delta_total.to(out.dtype)
        return out


@dataclass
class LayerPatchOperator:
    """Rank-R_tot pre-RoPE spherical KV patch operator for a single KV-producing layer."""

    cache_idx: int
    n_kv_heads: int
    head_dim: int
    layer_type: Optional[str]
    has_k_norm: bool
    k_norm_weight: Optional[torch.Tensor]
    has_v_norm: bool
    L_patch: torch.Tensor  # [2 * d_kv, R_tot] bf16
    R_patch: torch.Tensor  # [R_tot, 2 * d_kv] bf16
    scale: float = 1.0

    def negated(self) -> "LayerPatchOperator":
        return LayerPatchOperator(
            cache_idx=self.cache_idx,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            layer_type=self.layer_type,
            has_k_norm=self.has_k_norm,
            k_norm_weight=self.k_norm_weight,
            has_v_norm=self.has_v_norm,
            L_patch=(-self.L_patch).clone(),
            R_patch=self.R_patch.clone(),
            scale=self.scale,
        )


@dataclass
class EvoKVPatchPlan:
    slot_name: str
    operators: List[LayerPatchOperator]


class EvoKVManager:
    """End-to-end manager for Causal Nullspace Page Shielding & Coupled Spherical Rank-R Page Patching."""

    TARGET_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
    TARGET_MLP_PROJS = ("up_proj", "down_proj")

    def __init__(
        self,
        model: nn.Module,
        spec: BackboneKVSpec,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        cap_rank: int = 64,
        shield_enabled: bool = True,
        adapt_layers: Optional[Sequence[int]] = None,
        target_attn_projs: Optional[Sequence[str]] = None,
        target_mlp_projs: Optional[Sequence[str]] = None,
    ) -> None:
        self.model = model
        self.spec = spec
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.cap_rank = cap_rank
        self.shield_enabled = shield_enabled
        self.adapt_layers = list(adapt_layers) if adapt_layers is not None else list(range(len(spec.decoder_layers)))
        self.target_attn_projs = tuple(target_attn_projs) if target_attn_projs is not None else self.TARGET_ATTN_PROJS
        self.target_mlp_projs = tuple(target_mlp_projs) if target_mlp_projs is not None else self.TARGET_MLP_PROJS

        self.attn_v_core: Dict[int, torch.Tensor] = {}   # for q_proj, k_proj, v_proj [d_model, r_core]
        self.o_v_core: Dict[int, torch.Tensor] = {}      # for o_proj [n_q * head_dim, r_core]
        self.up_v_core: Dict[int, torch.Tensor] = {}     # for up_proj [d_model post_attn_ln, r_core]
        self.mlp_v_core: Dict[int, torch.Tensor] = {}    # for down_proj [d_ffn, r_core]

        # Precomputed Manifold-Consistent Wiener Estimators & Consumer Readout Metrics per KV cache layer:
        self.psi_wiener: Dict[int, torch.Tensor] = {}
        self.psi_iso: Dict[int, torch.Tensor] = {}
        self.tangent_gain: Dict[int, torch.Tensor] = {}
        self.readout_metric: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.active_anchor_snippets: List[torch.Tensor] = []

        self.wrapped_modules: Dict[Tuple[int, str], NullspaceShieldedLinear] = {}
        self._rope_cache: Dict[Tuple[int, Optional[str], int], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, seq_len: int, head_dim: int, layer_type: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (head_dim, layer_type, 0)
        cur = self._rope_cache.get(key, None)
        if cur is None or cur[0].shape[2] < seq_len:
            t_len = max(seq_len, 2048)
            cur = compute_layer_rope_fp32(self.spec.rotary_emb, t_len, head_dim, self.device, layer_type=layer_type)
            self._rope_cache[key] = cur
        return cur[0][:, :, :seq_len, :], cur[1][:, :, :seq_len, :]

    def _extract_combined_basis(
        self, X_exact_list: List[torch.Tensor], X_cap_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """Builds an orthonormal basis spanning 100% of `X_exact_list` (system/tool anchor prefix -> rho == 0!)
        plus the top-`cap_rank` principal directions of `X_cap_list` (general reasoning capability prompts).
        Uses row-unit-normalized float64 GPU Gram contraction + small-matrix CPU symmetric `eigh`, avoiding
        both SM120 cuSOLVER quirks and ARM64 OpenBLAS rectangular `dgesdd`/`dgeqrf` stalls on large `d_ffn`.
        """
        def _polar_orthonormalize(V_d: torch.Tensor) -> torch.Tensor:
            if V_d.shape[1] == 0:
                return V_d
            G = (V_d.transpose(0, 1) @ V_d).cpu()
            G = 0.5 * (G + G.transpose(0, 1))
            ev, uv = torch.linalg.eigh(G)
            keep_m = ev > 1e-13
            if not bool(keep_m.any()):
                return V_d[:, :0]
            uv_k = uv[:, keep_m]
            ev_k = ev[keep_m]
            whitener = (uv_k * ev_k.rsqrt().unsqueeze(0)) @ uv_k.transpose(0, 1)
            return V_d @ whitener.to(device=V_d.device, dtype=torch.float64)

        X_ex_raw = torch.nan_to_num(
            torch.cat(X_exact_list, dim=0).to(device=self.device, dtype=torch.float64),
            nan=0.0, posinf=1e4, neginf=-1e4,
        )
        X_ex_unit = F.normalize(X_ex_raw, p=2, dim=-1, eps=1e-12)
        d_in = X_ex_unit.shape[1]
        max_total_r = min(max(d_in // 2, X_ex_unit.shape[0] + 16), X_ex_unit.shape[0] + self.cap_rank, d_in - 16)

        G_ex = (X_ex_unit @ X_ex_unit.transpose(0, 1)).cpu()
        G_ex = 0.5 * (G_ex + G_ex.transpose(0, 1))
        ev_ex, uv_ex = torch.linalg.eigh(G_ex)
        keep_ex = ev_ex > 1e-14
        if bool(keep_ex.any()):
            ev_sel = ev_ex[keep_ex].flip(0)[:max_total_r]
            uv_sel = uv_ex[:, keep_ex].flip(1)[:, :max_total_r]
            coeff_ex = (uv_sel * ev_sel.rsqrt().unsqueeze(0)).to(device=self.device, dtype=torch.float64)
            q_ex_d = _polar_orthonormalize(X_ex_unit.transpose(0, 1) @ coeff_ex)
        else:
            q_ex_d = torch.zeros((d_in, 0), device=self.device, dtype=torch.float64)

        q_ex_cpu = q_ex_d.float().cpu().contiguous()
        if q_ex_cpu.shape[1] >= max_total_r or not X_cap_list:
            out = q_ex_cpu[:, :max_total_r].contiguous()
            assert torch.isfinite(out).all(), "Non-finite q_ex_cpu in _extract_combined_basis"
            return out

        rem_r = max_total_r - q_ex_cpu.shape[1]
        X_cap_cat = torch.cat(X_cap_list, dim=0)
        if X_cap_cat.shape[0] > 768:
            idx_sub = torch.linspace(0, X_cap_cat.shape[0] - 1, 768).long()
            X_cap_cat = X_cap_cat[idx_sub]
        X_cap_raw = torch.nan_to_num(
            X_cap_cat.to(device=self.device, dtype=torch.float64), nan=0.0, posinf=1e4, neginf=-1e4
        )
        X_cap_unit = F.normalize(X_cap_raw, p=2, dim=-1, eps=1e-12)
        if q_ex_d.shape[1] > 0:
            X_cap_orth = X_cap_unit - (X_cap_unit @ q_ex_d) @ q_ex_d.transpose(0, 1)
            X_cap_orth = X_cap_orth - (X_cap_orth @ q_ex_d) @ q_ex_d.transpose(0, 1)
        else:
            X_cap_orth = X_cap_unit

        q_sub = min(rem_r, X_cap_orth.shape[0], d_in - q_ex_cpu.shape[1])
        if q_sub > 0 and float(X_cap_orth.norm().item()) > 1e-8:
            G_cap = (X_cap_orth @ X_cap_orth.transpose(0, 1)).cpu()
            G_cap = 0.5 * (G_cap + G_cap.transpose(0, 1))
            ev_c, uv_c = torch.linalg.eigh(G_cap)
            keep_c = ev_c > 1e-11
            if bool(keep_c.any()):
                ev_c_sel = ev_c[keep_c].flip(0)[:q_sub]
                uv_c_sel = uv_c[:, keep_c].flip(1)[:, :q_sub]
                coeff_c = (uv_c_sel * ev_c_sel.rsqrt().unsqueeze(0)).to(device=self.device, dtype=torch.float64)
                v_add_d = X_cap_orth.transpose(0, 1) @ coeff_c
                if q_ex_d.shape[1] > 0:
                    v_add_d = v_add_d - q_ex_d @ (q_ex_d.transpose(0, 1) @ v_add_d)
                v_add_d = _polar_orthonormalize(v_add_d)
                if v_add_d.shape[1] > 0:
                    q_add_cpu = v_add_d.float().cpu().contiguous()
                    combined = torch.cat([q_ex_cpu, q_add_cpu], dim=1).contiguous()
                    assert torch.isfinite(combined).all(), "Non-finite combined v_core in _extract_combined_basis"
                    return combined
        assert torch.isfinite(q_ex_cpu).all(), "Non-finite fallback q_ex_cpu"
        return q_ex_cpu.contiguous()

    @torch.no_grad()
    def calibrate_subspaces_and_wrap(
        self,
        exact_anchor_ids_list: Sequence[torch.Tensor],
        cap_calib_ids_list: Sequence[torch.Tensor],
        active_calib_ids_list: Sequence[torch.Tensor],
    ) -> None:
        """1. Extracts V_core per input space (`q/k/v/up`, `o_proj`, `down_proj`) so exact anchor pages hit rho == 0.
           2. Collects true post-norm unroped KV states S_0 and pre-projection states H_0 on unlabeled active traces
              to precompute the exact Manifold-Consistent Subspace Wiener Estimator `Psi_wiener` & `tangent_gain`.
           3. Wraps target modules with `NullspaceShieldedLinear`.
        """
        self.active_anchor_snippets = [t[:, :192].clone() for t in active_calib_ids_list[:3]]

        if self.shield_enabled:
            q_ex_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            o_ex_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            u_ex_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            m_ex_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}

            q_cp_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            o_cp_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            u_cp_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}
            m_cp_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.adapt_layers}

            mode = {"phase": "exact"}
            hooks = []
            for l_idx in self.adapt_layers:
                blk = self.spec.decoder_layers[l_idx]
                if hasattr(blk.self_attn, "q_proj"):
                    def _mk_q(li: int):
                        def _hk(_m, args):
                            t = args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu()
                            (q_ex_buf if mode["phase"] == "exact" else q_cp_buf)[li].append(t)
                        return _hk
                    hooks.append(blk.self_attn.q_proj.register_forward_pre_hook(_mk_q(l_idx)))
                if hasattr(blk.self_attn, "o_proj"):
                    def _mk_o(li: int):
                        def _hk(_m, args):
                            t = args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu()
                            (o_ex_buf if mode["phase"] == "exact" else o_cp_buf)[li].append(t)
                        return _hk
                    hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_mk_o(l_idx)))
                if hasattr(blk, "mlp") and hasattr(blk.mlp, "up_proj"):
                    def _mk_u(li: int):
                        def _hk(_m, args):
                            t = args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu()
                            (u_ex_buf if mode["phase"] == "exact" else u_cp_buf)[li].append(t)
                        return _hk
                    hooks.append(blk.mlp.up_proj.register_forward_pre_hook(_mk_u(l_idx)))
                if hasattr(blk, "mlp") and hasattr(blk.mlp, "down_proj"):
                    def _mk_m(li: int):
                        def _hk(_m, args):
                            t = args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu()
                            (m_ex_buf if mode["phase"] == "exact" else m_cp_buf)[li].append(t)
                        return _hk
                    hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_m(l_idx)))

            for ids in exact_anchor_ids_list:
                _ = self.model(input_ids=ids.to(self.device), use_cache=True)

            mode["phase"] = "cap"
            for ids in cap_calib_ids_list:
                _ = self.model(input_ids=ids.to(self.device), use_cache=True)

            for h in hooks:
                h.remove()

            for l_idx in self.adapt_layers:
                if q_ex_buf[l_idx]:
                    self.attn_v_core[l_idx] = self._extract_combined_basis(q_ex_buf[l_idx], q_cp_buf[l_idx])
                if o_ex_buf[l_idx]:
                    self.o_v_core[l_idx] = self._extract_combined_basis(o_ex_buf[l_idx], o_cp_buf[l_idx])
                if u_ex_buf[l_idx]:
                    self.up_v_core[l_idx] = self._extract_combined_basis(u_ex_buf[l_idx], u_cp_buf[l_idx])
                if m_ex_buf[l_idx]:
                    self.mlp_v_core[l_idx] = self._extract_combined_basis(m_ex_buf[l_idx], m_cp_buf[l_idx])
                q_ex_buf[l_idx].clear(); o_ex_buf[l_idx].clear(); u_ex_buf[l_idx].clear(); m_ex_buf[l_idx].clear()
                q_cp_buf[l_idx].clear(); o_cp_buf[l_idx].clear(); u_cp_buf[l_idx].clear(); m_cp_buf[l_idx].clear()

            # Pass 2: Precompute Manifold-Consistent Subspace Wiener Estimator `Psi_wiener` & `tangent_gain`
            kv_dec_to_c = {d.decoder_idx: d.cache_idx for d in self.spec.kv_Specs}
            h_act_buf: Dict[int, List[torch.Tensor]] = {d.cache_idx: [] for d in self.spec.kv_Specs}
            s_act_buf: Dict[int, List[torch.Tensor]] = {d.cache_idx: [] for d in self.spec.kv_Specs}
            hooks2 = []

            for kv_d in self.spec.kv_Specs:
                li = kv_d.decoder_idx
                ci = kv_d.cache_idx
                blk = self.spec.decoder_layers[li]

                def _mk_h_act(c_i: int):
                    def _hk(_m, args):
                        # Drop sink token 0 so linear covariance isn't skewed by attention sink
                        h_act_buf[c_i].append(args[0].detach()[0, 1:, :].float().cpu())
                    return _hk

                hooks2.append(blk.self_attn.k_proj.register_forward_pre_hook(_mk_h_act(ci)))

            for ids in active_calib_ids_list:
                if ids.shape[1] < 8:
                    continue
                out_a = self.model(input_ids=ids.to(self.device), use_cache=True)
                kv_a: DynamicCache = out_a.past_key_values
                Ta = int(ids.shape[1])
                for kv_d in self.spec.kv_Specs:
                    ci = kv_d.cache_idx
                    cos_t, sin_t = self._get_rope(Ta, kv_d.head_dim, kv_d.layer_type)
                    ku = exact_rope_unwrap_fp32(kv_a.layers[ci].keys[:, :, :Ta, :], cos_t, sin_t)[0, :, 1:, :]
                    vu = kv_a.layers[ci].values[0, :, 1:Ta, :].float()
                    dj_tok = torch.cat(
                        [ku.transpose(0, 1).reshape(Ta - 1, kv_d.d_kv).float(), vu.transpose(0, 1).reshape(Ta - 1, kv_d.d_kv)],
                        dim=-1,
                    )
                    s_act_buf[ci].append(dj_tok.cpu())

            for h in hooks2:
                h.remove()

            for kv_d in self.spec.kv_Specs:
                ci = kv_d.cache_idx
                li = kv_d.decoder_idx
                if not s_act_buf[ci]:
                    continue
                S_mat = torch.cat(s_act_buf[ci], dim=0).to(self.device)  # [N_tok, 2*d_kv]
                H_mat = torch.cat(h_act_buf[ci], dim=0).to(self.device)  # [N_tok, d_model]
                s_act_buf[ci].clear(); h_act_buf[ci].clear()

                blk = self.spec.decoder_layers[li]
                WK0 = blk.self_attn.k_proj.weight.detach().float()
                WV0 = blk.self_attn.v_proj.weight.detach().float()

                # Compute exact per-head tangent scale g_K = ||w_kn||_rms / pre_k_rms, g_V = 1 / pre_v_rms
                k_raw = (H_mat @ WK0.transpose(0, 1)).view(-1, kv_d.n_kv_heads, kv_d.head_dim)
                if kv_d.has_k_norm:
                    rms_k = torch.sqrt(k_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)  # [H_kv]
                    gain_k = (1.0 / rms_k).unsqueeze(-1).expand(kv_d.n_kv_heads, kv_d.head_dim).reshape(-1)
                    if kv_d.k_norm_weight is not None:
                        w_kn = kv_d.k_norm_weight.to(self.device).float().repeat(kv_d.n_kv_heads)
                        gain_k = gain_k * w_kn
                else:
                    gain_k = torch.ones(kv_d.d_kv, device=self.device, dtype=torch.float32)

                if kv_d.has_v_norm:
                    v_raw = (H_mat @ WV0.transpose(0, 1)).view(-1, kv_d.n_kv_heads, kv_d.head_dim)
                    rms_v = torch.sqrt(v_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                    gain_v = (1.0 / rms_v).unsqueeze(-1).expand(kv_d.n_kv_heads, kv_d.head_dim).reshape(-1)
                else:
                    gain_v = torch.ones(kv_d.d_kv, device=self.device, dtype=torch.float32)

                self.tangent_gain[ci] = torch.cat([gain_k, gain_v], dim=0).cpu()

                # Empirical Subspace-Restricted Wiener Estimator: S_mat -> H_mat @ P_perp (CPU Cholesky for SM120 safety)
                gram_s_cpu = (S_mat.transpose(0, 1) @ S_mat).cpu()
                eye_s_cpu = torch.eye(kv_d.d_joint, dtype=torch.float32)
                reg_w = 0.05 * float(torch.trace(gram_s_cpu).item() / max(kv_d.d_joint, 1)) + 1e-5
                chol_w = torch.linalg.cholesky(gram_s_cpu + reg_w * eye_s_cpu)

                if li in self.attn_v_core:
                    vc = self.attn_v_core[li].to(self.device)
                    H_perp = H_mat - (H_mat @ vc) @ vc.transpose(0, 1)
                else:
                    H_perp = H_mat

                rhs_w_cpu = (S_mat.transpose(0, 1) @ H_perp).cpu()
                psi_w = torch.cholesky_solve(rhs_w_cpu, chol_w)  # [2*d_kv, d_model]
                self.psi_wiener[ci] = psi_w.contiguous()

                # Isotropic unprojected baseline (CPU Cholesky for SM120 safety)
                W0_joint = torch.cat([WK0, WV0], dim=0)
                gram_iso_cpu = (W0_joint @ W0_joint.transpose(0, 1)).cpu()
                reg_i = 0.05 * float(torch.trace(gram_iso_cpu).item() / max(kv_d.d_joint, 1)) + 1e-5
                chol_i = torch.linalg.cholesky(gram_iso_cpu + reg_i * eye_s_cpu)
                psi_i = torch.cholesky_solve(W0_joint.cpu(), chol_i)
                self.psi_iso[ci] = psi_i.contiguous()

                # Build Consumer Readout Metric (M_read, M_inv) on GPU aggregating W_Q and W_O Gram energy
                n_kv_c, hd_c = kv_d.n_kv_heads, kv_d.head_dim
                gq_heads_g = torch.zeros((n_kv_c, hd_c, hd_c), device=self.device, dtype=torch.float32)
                go_heads_g = torch.zeros((n_kv_c, hd_c, hd_c), device=self.device, dtype=torch.float32)
                for c_dec in kv_d.consumer_decoder_indices:
                    c_attn = self.spec.decoder_layers[c_dec].self_attn
                    wq_m = c_attn.q_proj.base_linear if isinstance(c_attn.q_proj, NullspaceShieldedLinear) else c_attn.q_proj
                    wo_m = c_attn.o_proj.base_linear if isinstance(c_attn.o_proj, NullspaceShieldedLinear) else c_attn.o_proj
                    WQ_c = wq_m.weight.detach().to(self.device, dtype=torch.float32)
                    WO_c = wo_m.weight.detach().to(self.device, dtype=torch.float32)
                    nq_c = WQ_c.shape[0] // hd_c
                    grp_c = max(1, nq_c // n_kv_c)
                    qn_m = getattr(c_attn, "q_norm", None)
                    if qn_m is not None and getattr(qn_m, "with_scale", True) and hasattr(qn_m, "weight") and qn_m.weight is not None:
                        qw_c = qn_m.weight.detach().to(self.device, dtype=torch.float32)
                    else:
                        qw_c = torch.ones(hd_c, device=self.device, dtype=torch.float32)
                    WQ_g = WQ_c.view(n_kv_c, grp_c, hd_c, -1) * qw_c.view(1, 1, hd_c, 1)
                    WO_g = WO_c.view(-1, n_kv_c, grp_c, hd_c)
                    gq_heads_g += torch.einsum("ngdw,ngew->nde", WQ_g, WQ_g)
                    go_heads_g += torch.einsum("wngd,wnge->nde", WO_g, WO_g)
                gq_heads = gq_heads_g.cpu()
                go_heads = go_heads_g.cpu()
                mk_b, mki_b, mv_b, mvi_b = [], [], [], []
                for h_i in range(n_kv_c):
                    gq_n = gq_heads[h_i] / float(torch.trace(gq_heads[h_i]) / hd_c + 1e-8)
                    eq, vq = torch.linalg.eigh(gq_n)
                    eq = torch.clamp(eq, min=0.05)
                    mk_b.append(vq @ torch.diag(eq.sqrt()) @ vq.transpose(0, 1))
                    mki_b.append(vq @ torch.diag(eq.rsqrt()) @ vq.transpose(0, 1))
                    go_n = go_heads[h_i] / float(torch.trace(go_heads[h_i]) / hd_c + 1e-8)
                    eo, vo = torch.linalg.eigh(go_n)
                    eo = torch.clamp(eo, min=0.05)
                    mv_b.append(vo @ torch.diag(eo.sqrt()) @ vo.transpose(0, 1))
                    mvi_b.append(vo @ torch.diag(eo.rsqrt()) @ vo.transpose(0, 1))
                self.readout_metric[ci] = (
                    torch.block_diag(*mk_b, *mv_b).contiguous(),
                    torch.block_diag(*mki_b, *mvi_b).contiguous(),
                )

            torch.cuda.empty_cache()

        # Wrap target linear modules across adapted layers with exact matching input-space v_core!
        for l_idx in self.adapt_layers:
            blk = self.spec.decoder_layers[l_idx]
            vc_q = self.attn_v_core.get(l_idx, None)
            vc_o = self.o_v_core.get(l_idx, None)
            vc_u = self.up_v_core.get(l_idx, vc_q)
            vc_m = self.mlp_v_core.get(l_idx, None)

            for pname in self.target_attn_projs:
                if hasattr(blk.self_attn, pname):
                    orig = getattr(blk.self_attn, pname)
                    if isinstance(orig, nn.Linear):
                        use_vc = vc_o if pname == "o_proj" else vc_q
                        wrapped = NullspaceShieldedLinear(
                            orig, use_vc, rank=self.lora_rank, alpha=self.lora_alpha, shield_enabled=self.shield_enabled
                        )
                        setattr(blk.self_attn, pname, wrapped)
                        self.wrapped_modules[(l_idx, pname)] = wrapped

            if hasattr(blk, "mlp"):
                for pname in self.target_mlp_projs:
                    if hasattr(blk.mlp, pname):
                        orig = getattr(blk.mlp, pname)
                        if isinstance(orig, nn.Linear):
                            use_vc = vc_m if pname == "down_proj" else vc_u
                            wrapped = NullspaceShieldedLinear(
                                orig, use_vc, rank=self.lora_rank, alpha=self.lora_alpha, shield_enabled=self.shield_enabled
                            )
                            setattr(blk.mlp, pname, wrapped)
                            self.wrapped_modules[(l_idx, pname)] = wrapped

    def export_calibrated_state(self) -> Dict[str, object]:
        """Exports calibrated subspaces, Wiener estimators, and consumer readout metrics for instant reuse."""
        return {
            "attn_v_core": dict(self.attn_v_core),
            "o_v_core": dict(self.o_v_core),
            "up_v_core": dict(self.up_v_core),
            "mlp_v_core": dict(self.mlp_v_core),
            "psi_wiener": dict(self.psi_wiener),
            "psi_iso": dict(self.psi_iso),
            "tangent_gain": dict(self.tangent_gain),
            "readout_metric": dict(self.readout_metric),
            "active_anchor_snippets": list(self.active_anchor_snippets),
        }

    def load_calibrated_state_and_wrap(self, state: Dict[str, object]) -> None:
        """Attaches precalibrated state and wraps modules in <0.1s without re-running calibration forwards."""
        self.attn_v_core = dict(state["attn_v_core"])  # type: ignore[arg-type]
        self.o_v_core = dict(state["o_v_core"])        # type: ignore[arg-type]
        self.up_v_core = dict(state["up_v_core"])      # type: ignore[arg-type]
        self.mlp_v_core = dict(state["mlp_v_core"])    # type: ignore[arg-type]
        self.psi_wiener = dict(state["psi_wiener"])    # type: ignore[arg-type]
        self.psi_iso = dict(state["psi_iso"])          # type: ignore[arg-type]
        self.tangent_gain = dict(state["tangent_gain"])  # type: ignore[arg-type]
        self.readout_metric = dict(state["readout_metric"])  # type: ignore[arg-type]
        self.active_anchor_snippets = list(state["active_anchor_snippets"])  # type: ignore[arg-type]

        for l_idx in self.adapt_layers:
            blk = self.spec.decoder_layers[l_idx]
            vc_q = self.attn_v_core.get(l_idx, None)
            vc_o = self.o_v_core.get(l_idx, None)
            vc_u = self.up_v_core.get(l_idx, vc_q)
            vc_m = self.mlp_v_core.get(l_idx, None)

            for pname in self.target_attn_projs:
                if hasattr(blk.self_attn, pname):
                    orig = getattr(blk.self_attn, pname)
                    if isinstance(orig, nn.Linear):
                        use_vc = vc_o if pname == "o_proj" else vc_q
                        wrapped = NullspaceShieldedLinear(
                            orig, use_vc, rank=self.lora_rank, alpha=self.lora_alpha, shield_enabled=self.shield_enabled
                        )
                        setattr(blk.self_attn, pname, wrapped)
                        self.wrapped_modules[(l_idx, pname)] = wrapped

            if hasattr(blk, "mlp"):
                for pname in self.target_mlp_projs:
                    if hasattr(blk.mlp, pname):
                        orig = getattr(blk.mlp, pname)
                        if isinstance(orig, nn.Linear):
                            use_vc = vc_m if pname == "down_proj" else vc_u
                            wrapped = NullspaceShieldedLinear(
                                orig, use_vc, rank=self.lora_rank, alpha=self.lora_alpha, shield_enabled=self.shield_enabled
                            )
                            setattr(blk.mlp, pname, wrapped)
                            self.wrapped_modules[(l_idx, pname)] = wrapped

    @torch.no_grad()
    def profile_session_page_activity(
        self,
        session_ids: torch.Tensor,
        block_size: int = 16,
        rel_tol: float = 0.06,
    ) -> Tuple[BlockActivityMask, List[float]]:
        """Computes per-page orthogonal complement energy ratio rho_b across KV-producing adapted layers."""
        T = int(session_ids.shape[1])
        n_blocks = (T + block_size - 1) // block_size
        if not self.shield_enabled or not self.attn_v_core:
            return BlockActivityMask(block_size, list(range(n_blocks)), n_blocks), [1.0] * n_blocks

        sample_layers = [d.decoder_idx for d in self.spec.kv_Specs if d.decoder_idx in self.attn_v_core]
        if len(sample_layers) > 6:
            step = max(1, len(sample_layers) // 6)
            sample_layers = sample_layers[::step][:6]

        block_max_ratios = [0.0 for _ in range(n_blocks)]
        hooks = []

        for l_idx in sample_layers:
            blk = self.spec.decoder_layers[l_idx]
            vc = self.attn_v_core[l_idx].to(device=self.device, dtype=torch.float32)

            def _make_probe(vc_ref: torch.Tensor):
                def _hk(_mod, args):
                    xf = args[0].detach().reshape(T, -1).float()
                    orth = xf - (xf @ vc_ref) @ vc_ref.transpose(0, 1)
                    for b in range(n_blocks):
                        s, e = b * block_size, min(T, (b + 1) * block_size)
                        r = float(orth[s:e].norm().item() / (xf[s:e].norm().item() + 1e-8))
                        if r > block_max_ratios[b]:
                            block_max_ratios[b] = r
                return _hk

            target_mod = blk.self_attn.q_proj
            if isinstance(target_mod, NullspaceShieldedLinear):
                hooks.append(target_mod.base_linear.register_forward_pre_hook(_make_probe(vc)))
            else:
                hooks.append(target_mod.register_forward_pre_hook(_make_probe(vc)))

        _ = self.model(input_ids=session_ids.to(self.device), use_cache=False)
        for h in hooks:
            h.remove()

        active_idx = [b for b, r in enumerate(block_max_ratios) if r > rel_tol]
        return BlockActivityMask(block_size=block_size, active_block_indices=active_idx, total_blocks=n_blocks), block_max_ratios

    def run_online_lora_ttt_and_build_patch(
        self,
        slot_name: str,
        ttt_input_ids: torch.Tensor,
        ttt_loss_mask: Optional[torch.Tensor] = None,
        steps: int = 6,
        lr: float = 2.5e-3,
        use_wiener_cov: bool = True,
        use_interlayer_coupling: bool = True,
        inter_rank: int = 8,
        seed: int = 42,
    ) -> EvoKVPatchPlan:
        """Executes online multi-layer LoRA-TTT on `ttt_input_ids` and synthesizes the
           Manifold-Consistent Coupled Spherical Rank-R Patch Plan without history re-prefill.
        """
        ids = ttt_input_ids.to(self.device)
        probe_seqs = [ids] + [s.to(self.device) for s in self.active_anchor_snippets[:2]]
        heldout_seqs = [s.to(self.device) for s in self.active_anchor_snippets[2:5]]
        if int(ids.shape[1]) >= 96:
            heldout_seqs.insert(0, ids)

        # 1. Pre-TTT forward on tiny micro-windows (`X_ttt` + 2 short unlabeled active calibration traces + held-out val)
        kvs_pre: List[DynamicCache] = []
        heldout_kvs_pre: List[DynamicCache] = []
        with torch.no_grad():
            for w in self.wrapped_modules.values():
                w.ttt_active = False
            if use_interlayer_coupling:
                for p_ids in probe_seqs:
                    kvs_pre.append(self.model(input_ids=p_ids, use_cache=True).past_key_values)
            if use_wiener_cov:
                for h_ids in heldout_seqs:
                    heldout_kvs_pre.append(self.model(input_ids=h_ids, use_cache=True).past_key_values)

        # 2. Online LoRA-TTT gradient steps strictly on `X_ttt`
        params = []
        for idx, ((l_idx, pname), w) in enumerate(self.wrapped_modules.items()):
            w.reset_ttt_slot(seed=seed + idx)
            params.extend([w.ttt_A, w.ttt_B])

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            if ttt_loss_mask is not None:
                m = ttt_loss_mask.to(self.device)[:, 1:].float()
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
                ).view_as(targets)
                loss = (per_tok * m).sum() / (m.sum() + 1e-6)
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        step_deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        for key, w in self.wrapped_modules.items():
            step_deltas[key] = w.commit_ttt_slot(slot_name)

        # 3. Post-TTT forward on the same tiny micro-windows (`~8ms`)
        kvs_post: List[DynamicCache] = []
        with torch.no_grad():
            if use_interlayer_coupling:
                for p_ids in probe_seqs:
                    kvs_post.append(self.model(input_ids=p_ids, use_cache=True).past_key_values)

        plan = self._synthesize_patch_plan(
            slot_name=slot_name,
            step_deltas=step_deltas,
            kvs_pre=kvs_pre if use_interlayer_coupling else None,
            kvs_post=kvs_post if use_interlayer_coupling else None,
            probe_seqs=probe_seqs if use_interlayer_coupling else None,
            use_wiener_cov=use_wiener_cov,
            use_interlayer_coupling=use_interlayer_coupling,
            inter_rank=inter_rank,
        )

        # 4. Calibrate non-expansive global step shrinkage eta in [0.0, 1.0] strictly on held-out micro-probes
        if use_wiener_cov and heldout_seqs and len(heldout_kvs_pre) == len(heldout_seqs):
            self._calibrate_nonexpansive_scale(plan, heldout_seqs, heldout_kvs_pre)

        return plan

    @torch.no_grad()
    def _calibrate_nonexpansive_scale(
        self,
        plan: EvoKVPatchPlan,
        val_seqs: List[torch.Tensor],
        val_kvs_pre: Optional[List[DynamicCache]],
    ) -> None:
        """Calibrates 3-zone shrinkage (early, mid, late) strictly in [0.0, 1.0] on actual post-Triton BF16 states."""
        from ltkv.triton_sparse_paged import FusedSparsePagedPatchEngine, SparsePagedKVPool

        n_ops = len(plan.operators)
        if n_ops == 0:
            return
        third = max(1, n_ops // 3)
        tri_eng = FusedSparsePagedPatchEngine(self.spec, plan)

        prepared = []
        for idx, seq in enumerate(val_seqs):
            T_tot = int(seq.shape[1])
            if T_tot < 48 or val_kvs_pre is None or idx >= len(val_kvs_pre):
                continue
            sp = ((T_tot - 24) // 16) * 16
            if sp < 32:
                continue
            pref = seq[:, :sp]
            cont = seq[:, sp:]
            kv_ora = self.model(input_ids=pref, use_cache=True).past_key_values
            lg_ora = self.model(input_ids=cont, past_key_values=kv_ora, use_cache=False).logits[0].float()
            lp_ora = F.log_softmax(lg_ora, dim=-1)
            p_ora = lp_ora.exp()
            kv_0 = DynamicCache()
            for li, lyr in enumerate(val_kvs_pre[idx].layers):
                kv_0.update(lyr.keys[:, :, :sp, :].clone(), lyr.values[:, :, :sp, :].clone(), li)
            n_b = (sp + 15) // 16
            pool_0 = tri_eng.allocate_pool(num_blocks=n_b + 2, block_size=16)
            bt_0 = torch.arange(n_b, device=self.device, dtype=torch.int32).unsqueeze(0)
            tri_eng.import_dynamic_cache(kv_0, pool_0, bt_0[0], sp)
            ap_0, pos_0, vl_0, mp_0 = tri_eng.build_sparse_dispatch_metadata(bt_0, [sp], [list(range(n_b))], 16)
            prepared.append((pool_0, bt_0, sp, ap_0, pos_0, vl_0, mp_0, cont, p_ora, lp_ora))

        if not prepared:
            return

        def _set_zones(z0: float, z1: float, z2: float) -> None:
            for idx_op, op in enumerate(plan.operators):
                op.scale = z0 if idx_op < third else (z1 if idx_op < 2 * third else z2)
            tri_eng.update_plan(plan)

        def _eval_zones(z0: float, z1: float, z2: float) -> float:
            _set_zones(z0, z1, z2)
            tot_kl = 0.0
            for pool_0, bt_0, sp, ap_0, pos_0, vl_0, mp_0, cont, p_ora, lp_ora in prepared:
                pool_c = SparsePagedKVPool(
                    block_size=pool_0.block_size,
                    k_pools=[x.clone() for x in pool_0.k_pools],
                    v_pools=[x.clone() for x in pool_0.v_pools],
                )
                tri_eng.patch_sparse_pages(pool_c, ap_0, pos_0, vl_0, mp_0)
                kv_cand = tri_eng.export_dynamic_cache(pool_c, bt_0[0], sp)
                lg_cand = self.model(input_ids=cont, past_key_values=kv_cand, use_cache=False).logits[0].float()
                lp_cand = F.log_softmax(lg_cand, dim=-1)
                tot_kl += float((p_ora * (lp_ora - lp_cand)).sum(dim=-1).mean().item())
            return tot_kl / len(prepared)

        best_z = [0.0, 0.0, 0.0]
        best_kl = _eval_zones(*best_z)
        for u in [0.08, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0]:
            kl = _eval_zones(u, u, u)
            if kl < best_kl:
                best_kl = kl
                best_z = [u, u, u]

        for z_i in range(3):
            base_v = best_z[z_i]
            for cand in [0.0, max(0.0, round(base_v - 0.2, 2)), max(0.0, round(base_v - 0.08, 2)), min(1.0, round(base_v + 0.08, 2)), min(1.0, round(base_v + 0.2, 2))]:
                trial = list(best_z)
                trial[z_i] = cand
                kl = _eval_zones(*trial)
                if kl < best_kl:
                    best_kl = kl
                    best_z[z_i] = cand

        _set_zones(*best_z)

    @torch.no_grad()
    def _synthesize_patch_plan(
        self,
        slot_name: str,
        step_deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
        kvs_pre: Optional[List[DynamicCache]],
        kvs_post: Optional[List[DynamicCache]],
        probe_seqs: Optional[List[torch.Tensor]],
        use_wiener_cov: bool = True,
        use_interlayer_coupling: bool = True,
        inter_rank: int = 8,
    ) -> EvoKVPatchPlan:
        ops: List[LayerPatchOperator] = []

        for kv_desc in self.spec.kv_Specs:
            c_idx = kv_desc.cache_idx
            l_idx = kv_desc.decoder_idx
            d_kv = kv_desc.d_kv
            d_joint = kv_desc.d_joint

            wk_mod = self.wrapped_modules.get((l_idx, "k_proj"), None)
            wv_mod = self.wrapped_modules.get((l_idx, "v_proj"), None)

            if wk_mod is not None and wv_mod is not None and (c_idx in self.psi_wiener or c_idx in self.psi_iso):
                Bk, Ak = step_deltas[(l_idx, "k_proj")]  # GPU fp32
                Bv, Av = step_deltas[(l_idx, "v_proj")]
                tg = self.tangent_gain.get(c_idx, torch.ones(d_joint)).to(self.device)
                gk, gv = tg[:d_kv].unsqueeze(1), tg[d_kv:].unsqueeze(1)

                if use_wiener_cov and c_idx in self.psi_wiener:
                    # O(d_joint * d_model * r) zero-inversion online synthesis!
                    Psi = self.psi_wiener[c_idx].to(self.device)  # [2*d_kv, d_model]
                    Lk = Psi @ Ak.transpose(0, 1)                 # [2*d_kv, r]
                    Lv = Psi @ Av.transpose(0, 1)                 # [2*d_kv, r]
                    L_intra = torch.cat([Lk, Lv], dim=1).cpu()
                    z_pad = torch.zeros((d_kv, Bk.shape[1]), device=self.device, dtype=torch.float32)
                    R_intra = torch.cat(
                        [
                            torch.cat([Bk * gk, z_pad], dim=0),
                            torch.cat([z_pad, Bv * gv], dim=0),
                        ],
                        dim=1,
                    ).transpose(0, 1).cpu()
                else:
                    # Isotropic baseline using tangent-scaled Bk, Bv + unprojected W0 pseudoinverse
                    Psi_i = self.psi_iso[c_idx].to(self.device)
                    # Scale rows of Psi_i inversely by tangent_gain so units match post-norm S_0
                    inv_tg = (1.0 / torch.clamp(tg.abs(), min=1e-4)).unsqueeze(1)
                    Psi_i_scaled = Psi_i * inv_tg
                    Lk = Psi_i_scaled @ Ak.transpose(0, 1)
                    Lv = Psi_i_scaled @ Av.transpose(0, 1)
                    L_intra = torch.cat([Lk, Lv], dim=1).cpu()
                    z_pad = torch.zeros((d_kv, Bk.shape[1]), device=self.device, dtype=torch.float32)
                    R_intra = torch.cat(
                        [
                            torch.cat([Bk * gk, z_pad], dim=0),
                            torch.cat([z_pad, Bv * gv], dim=0),
                        ],
                        dim=1,
                    ).transpose(0, 1).cpu()
            else:
                L_intra = torch.zeros((d_joint, 0), dtype=torch.float32)
                R_intra = torch.zeros((0, d_joint), dtype=torch.float32)

            L_parts = [L_intra] if L_intra.shape[1] > 0 else []
            R_parts = [R_intra] if R_intra.shape[0] > 0 else []

            # Coupled Inter-Layer Drift Correction calibrated across micro-windows
            if (
                use_interlayer_coupling
                and kvs_pre is not None
                and kvs_post is not None
                and probe_seqs is not None
                and l_idx > 0
                and inter_rank > 0
            ):
                s0_chunks, s1_chunks = [], []
                for p_ids, kv0, kv1 in zip(probe_seqs, kvs_pre, kvs_post):
                    Tp = int(p_ids.shape[1])
                    cos_t, sin_t = self._get_rope(Tp, kv_desc.head_dim, kv_desc.layer_type)
                    k0 = exact_rope_unwrap_fp32(kv0.layers[c_idx].keys[:, :, :Tp, :], cos_t, sin_t)
                    v0 = kv0.layers[c_idx].values[:, :, :Tp, :].float()
                    k1 = exact_rope_unwrap_fp32(kv1.layers[c_idx].keys[:, :, :Tp, :], cos_t, sin_t)
                    v1 = kv1.layers[c_idx].values[:, :, :Tp, :].float()

                    s0_chunks.append(
                        torch.cat(
                            [k0[0, :, 1:, :].transpose(0, 1).reshape(Tp - 1, d_kv), v0[0, :, 1:, :].transpose(0, 1).reshape(Tp - 1, d_kv)],
                            dim=-1,
                        ).float()
                    )
                    s1_chunks.append(
                        torch.cat(
                            [k1[0, :, 1:, :].transpose(0, 1).reshape(Tp - 1, d_kv), v1[0, :, 1:, :].transpose(0, 1).reshape(Tp - 1, d_kv)],
                            dim=-1,
                        ).float()
                    )

                S0_g = torch.cat(s0_chunks, dim=0)  # GPU [M_p, 2*d_kv]
                S1_g = torch.cat(s1_chunks, dim=0)
                if L_intra.shape[1] > 0:
                    pred_g = (S0_g @ L_intra.to(self.device)) @ R_intra.to(self.device)
                else:
                    pred_g = torch.zeros_like(S0_g)
                E_res_g = (S1_g - S0_g) - pred_g  # [M_p, 2*d_kv]

                K_gram_cpu = (S0_g @ S0_g.transpose(0, 1)).cpu()
                M_p = K_gram_cpu.shape[0]
                damping = 0.35 * float(torch.trace(K_gram_cpu).item() / max(M_p, 1)) + 1e-5
                chol_k = torch.linalg.cholesky(K_gram_cpu + damping * torch.eye(M_p))
                alpha_dual = torch.cholesky_solve(E_res_g.cpu(), chol_k).to(self.device)  # [M_p, 2*d_kv]

                q_s_cpu, r_s_cpu = torch.linalg.qr(S0_g.transpose(0, 1).cpu(), mode="reduced")
                core_gpu = r_s_cpu.to(self.device) @ alpha_dual  # [M_p, 2*d_kv] on GPU
                if c_idx in self.readout_metric:
                    M_read, M_inv = self.readout_metric[c_idx]
                    cm_gpu = core_gpu @ M_read.to(self.device)  # [M_p, 2*d_kv] on GPU
                    if cm_gpu.shape[0] < cm_gpu.shape[1]:
                        gram_m = (cm_gpu @ cm_gpu.transpose(0, 1)).detach().float().cpu()
                        evals, evecs = torch.linalg.eigh(gram_m)
                        pos_mask = evals > 1e-11
                        rk = min(inter_rank, int(pos_mask.sum().item()))
                        if rk > 0:
                            s_top = torch.sqrt(torch.clamp(evals[-rk:].flip(0), min=1e-12))
                            u_top = evecs[:, -rk:].flip(1)
                            vh_top = ((u_top.transpose(0, 1).to(self.device) @ cm_gpu) / s_top.to(self.device).unsqueeze(1)).cpu()
                            L_inter = q_s_cpu @ (u_top * s_top.unsqueeze(0))
                            R_inter = vh_top @ M_inv
                            L_parts.append(L_inter * 0.85)
                            R_parts.append(R_inter)
                    else:
                        u_c, s_c, vh_c = _safe_cpu_svd(cm_gpu)
                        rk = min(inter_rank, int((s_c > 1e-6).sum().item()))
                        if rk > 0:
                            L_inter = q_s_cpu @ (u_c[:, :rk] * s_c[:rk].unsqueeze(0))
                            R_inter = vh_c[:rk, :] @ M_inv
                            L_parts.append(L_inter * 0.85)
                            R_parts.append(R_inter)
                else:
                    u_c, s_c, vh_c = _safe_cpu_svd(core_gpu)
                    rk = min(inter_rank, int((s_c > 1e-6).sum().item()))
                    if rk > 0:
                        L_inter = q_s_cpu @ (u_c[:, :rk] * s_c[:rk].unsqueeze(0))
                        R_inter = vh_c[:rk, :]
                        L_parts.append(L_inter * 0.85)
                        R_parts.append(R_inter)

            if L_parts:
                L_cat = torch.cat(L_parts, dim=1).to(device=self.device, dtype=torch.bfloat16).contiguous()
                R_cat = torch.cat(R_parts, dim=0).to(device=self.device, dtype=torch.bfloat16).contiguous()
            else:
                L_cat = torch.zeros((d_joint, 1), device=self.device, dtype=torch.bfloat16)
                R_cat = torch.zeros((1, d_joint), device=self.device, dtype=torch.bfloat16)

            ops.append(
                LayerPatchOperator(
                    cache_idx=c_idx,
                    n_kv_heads=kv_desc.n_kv_heads,
                    head_dim=kv_desc.head_dim,
                    layer_type=kv_desc.layer_type,
                    has_k_norm=kv_desc.has_k_norm,
                    k_norm_weight=kv_desc.k_norm_weight.to(self.device) if kv_desc.k_norm_weight is not None else None,
                    has_v_norm=kv_desc.has_v_norm,
                    L_patch=L_cat,
                    R_patch=R_cat,
                )
            )

        return EvoKVPatchPlan(slot_name=slot_name, operators=ops)

    @torch.no_grad()
    def apply_patch_plan_eager(
        self,
        cache: DynamicCache,
        plan: EvoKVPatchPlan,
        mask: BlockActivityMask,
    ) -> DynamicCache:
        """Reference PyTorch eager execution of sparse-page spherical rank-R KV patching."""
        out = DynamicCache()
        T = int(cache.layers[0].keys.shape[2])

        for op in plan.operators:
            k_src = cache.layers[op.cache_idx].keys
            v_src = cache.layers[op.cache_idx].values
            if len(mask.active_block_indices) == 0 or op.L_patch.numel() == 0 or op.scale == 0.0:
                out.update(k_src.clone(), v_src.clone(), op.cache_idx)
                continue

            k_new = k_src.clone()
            v_new = v_src.clone()
            cos_t, sin_t = self._get_rope(T, op.head_dim, op.layer_type)
            d_kv = op.n_kv_heads * op.head_dim
            Lp = op.L_patch.float()
            Rp = op.R_patch.float()

            for b_idx in mask.active_block_indices:
                s, e = b_idx * mask.block_size, min(T, (b_idx + 1) * mask.block_size)
                s_eff = max(s, 1)
                if s_eff >= e:
                    continue
                n = e - s_eff
                c_b, s_b = cos_t[:, :, s_eff:e, :], sin_t[:, :, s_eff:e, :]
                k_un = exact_rope_unwrap_fp32(k_new[:, :, s_eff:e, :], c_b, s_b).float()
                v_un = v_new[:, :, s_eff:e, :].float()

                joint = torch.cat(
                    [k_un.transpose(1, 2).reshape(n, d_kv), v_un.transpose(1, 2).reshape(n, d_kv)],
                    dim=-1,
                )
                patched = joint + op.scale * ((joint @ Lp) @ Rp)
                kp = patched[:, :d_kv].view(1, n, op.n_kv_heads, op.head_dim).transpose(1, 2).to(k_new.dtype)
                vp = patched[:, d_kv:].view(1, n, op.n_kv_heads, op.head_dim).transpose(1, 2).to(v_new.dtype)

                kp, vp = spherical_knorm_vnorm_project(
                    kp,
                    vp,
                    op.has_k_norm,
                    op.k_norm_weight,
                    op.has_v_norm,
                    k_base=k_un,
                    v_base=v_un,
                )
                k_new[:, :, s_eff:e, :] = exact_rope_wrap_fp32(kp, c_b, s_b)
                v_new[:, :, s_eff:e, :] = vp

            out.update(k_new, v_new, op.cache_idx)
        return out
