"""Isolated P2-A / V3.4 Single-Backbone Unified Flow-Secant Architecture (`46.59M` Params).

Compresses the `88.19M` two-backbone (`V2.7 C2 Macro` + `V3.2 Secant Micro`) cascade into ONE
weight-shared `6L` equivariant backbone (`-47.2%` parameters vs `V3.2`, `-25.4%` vs `62.44M`
Prophet Teacher) that natively serves BOTH:
  - `V3.4a (K = 2 @ ~1.88 ms/crystal)`: `pass_id = 0`, `lam = 0.5 (sec=None) -> 1.0 (sec=s1)`;
  - `V3.4b (K = 4 @ ~3.75 ms/crystal)`: Two-Cycle Restart `(pass_id=0: 0.5 -> 1.0) + (pass_id=1: 0.5 -> 1.0)`
    on the EXACT SAME `46.59M` weights, resetting `secant_state = None` at Step 3 so Step 4's secant
    finite-difference probes pure local intra-basin Hessian curvature.

Key Mathematical Invariants:
  1. Dual-Scale Velocity Decomposition:
       `w_cart = (1 - pass_id) * w_macro_x + w_micro_spring_secant_x(R_{x,b})`
       `w_strain = (1 - pass_id) * w_macro_eps + w_micro_secant_eps(R_{eps,b})`
  2. Detached O(3) x T^3 x S_N x 2x2x2-Supercell Invariant Force/Stress-Contracting Trust Region:
       `f_p6_b = stopgrad((mean_{i in b} (||F_hat_i||_2^2 + 1e-12)^3)^(1/6))`
       `s_rms_gpa_b = stopgrad(sqrt(||sigma_hat_sym_gpa||_F^2 / 3 + 1e-12))`
       `R_{x,b} = r_x_min + (r_x_max - r_x_min) * tanh(f_p6_b / f_0)` in `[0.15, 0.50] A`
       `R_{eps,b} = r_eps_min + (r_eps_max - r_eps_min) * tanh(s_rms_gpa_b / s_0)` in `[0.02, 0.10]`
  3. Bit-Exact Step-0 Warm-Start (`warm_start_from_v27_and_v32`):
     Loads `6L` trunk + `AdaLN` + `DirectHeads` + `aux_energy_head` 100% from `V2.7 C2`, loads
     `force_distill_head` & `stress_distill_head` un-zeroed + inner micro/spring/secant MLPs from
     `V3.2`, and zero-initializes ONLY `pass1_cond_mlp[-1]` and the 6 final micro/spring/secant
     output projections -> BOTH `K=2` and `K=4` equal `V2.7 C2 (K=2)` bit-for-bit at Step 0!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from e3nn import o3

from prophet_flow.manifold.crystal_quotient import (
    mod_unit_interval,
    project_zero_com,
    step_fractional_coords,
)
from prophet_flow.manifold.log_metric_strain import exp_strain_step
from prophet_flow.models.direct_heads import (
    DirectStrainVelocityHead,
    DirectVelocityXHead,
)
from prophet_flow.models.mcsd_flow_backbone import (
    DEFAULT_PROPHET_CKPT,
    build_pbc_radius_graph,
)
from prophet_flow.models.v30_micro_refiner import (
    EV_PER_A3_TO_GPA,
    ForceConditionedTrustRegionXHead,
    StressConditionedTrustRegionStrainHead,
    V30MicroRefinerModel,
)
from prophet.model import bessel_basis, polynomial_cutoff, scatter


class V34ForceContractingXHead(ForceConditionedTrustRegionXHead):
    """Force-conditioned micro + edge-spring + secant displacement head with per-graph detached trust radius `r_max_graph`."""

    def forward(
        self,
        s_ffn: torch.Tensor,
        node_irreps: torch.Tensor,
        cond_node: torch.Tensor,
        pred_forces: torch.Tensor,
        force_gated_1o: torch.Tensor,
        stress_invariants_graph: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        delta_u_edge: Optional[torch.Tensor] = None,
        delta_u_prev: Optional[torch.Tensor] = None,
        forces_prev: Optional[torch.Tensor] = None,
        r_max_graph: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N = s_ffn.shape[0]
        if N == 0 or num_graphs == 0:
            return torch.zeros((N, 3), dtype=s_ffn.dtype, device=s_ffn.device)

        p_dtype = self.precond_gate[0].weight.dtype
        s_in = s_ffn.to(p_dtype)
        c_in = cond_node.to(p_dtype)
        irr_norm = self.norm_irr(node_irreps.to(p_dtype))

        bb_1o = self.lin_disp_in(irr_norm).view(N, self.vec_channels, 3)
        fg_1o = force_gated_1o.to(p_dtype)
        pf_1o = pred_forces.to(p_dtype).unsqueeze(1)
        combined_1o = torch.cat([bb_1o, fg_1o, pf_1o], dim=1)

        f_mag = torch.sqrt(torch.sum(pred_forces.to(torch.float32) ** 2, dim=-1, keepdim=True) + 1e-12)
        log_f_mag = torch.log1p(f_mag).to(p_dtype)
        s_inv_node = stress_invariants_graph.to(p_dtype).index_select(0, batch)

        gates = self.precond_gate(torch.cat([s_in, c_in, log_f_mag, s_inv_node], dim=-1)).unsqueeze(-1)
        gated_1o = (combined_1o * gates).reshape(N, self.total_vec_channels * 3)
        raw_u = self.lin_disp_out(gated_1o)

        delta_u_sec: Optional[torch.Tensor] = None
        if self.enable_secant_memory and delta_u_prev is not None and forces_prev is not None:
            work_sec_dt = torch.float64 if pred_forces.dtype == torch.float64 else torch.float32
            du1_w = delta_u_prev.to(work_sec_dt)
            f1_w = forces_prev.to(work_sec_dt)
            f2_w = pred_forces.to(work_sec_dt)
            df_21_w = f2_w - f1_w

            dot_f2_f1 = torch.asinh(torch.sum(f2_w * f1_w, dim=-1))
            curv_sec = torch.asinh(torch.sum((-df_21_w) * du1_w, dim=-1) / 0.01)
            du1_norm = torch.sqrt(torch.sum(du1_w * du1_w, dim=-1) + 1e-12)
            df21_norm = torch.sqrt(torch.sum(df_21_w * df_21_w, dim=-1) + 1e-12)
            f2_norm = torch.sqrt(torch.sum(f2_w * f2_w, dim=-1) + 1e-12)
            f1_norm = torch.sqrt(torch.sum(f1_w * f1_w, dim=-1) + 1e-12)

            sec_scalars = torch.stack(
                [
                    dot_f2_f1,
                    curv_sec,
                    torch.log1p(du1_norm / 0.02),
                    torch.log1p(df21_norm / 0.05),
                    torch.log1p(f2_norm),
                    torch.log1p(f1_norm),
                ],
                dim=-1,
            ).to(p_dtype)
            sec_bb_1o = self.lin_sec_1o(irr_norm).view(N, self.sec_vec_channels, 3)
            phys_sec_1o = torch.stack(
                [
                    (du1_w / 0.05).to(p_dtype),
                    df_21_w.to(p_dtype),
                    f2_w.to(p_dtype),
                    f1_w.to(p_dtype),
                ],
                dim=1,
            )
            sec_vec_cat = torch.cat([sec_bb_1o, phys_sec_1o], dim=1)
            sec_gates = self.sec_gate_mlp(
                torch.cat([s_in, c_in, s_inv_node, sec_scalars], dim=-1)
            ).unsqueeze(-1)
            sec_gated = (sec_vec_cat * sec_gates).reshape(N, self.total_sec_channels * 3)
            delta_u_sec = self.sec_disp_out(sec_gated)

        work_dt = torch.float64 if raw_u.dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            u_tot = raw_u.to(work_dt)
            if delta_u_edge is not None:
                u_tot = u_tot + delta_u_edge.to(work_dt)
            if delta_u_sec is not None:
                u_tot = u_tot + delta_u_sec.to(work_dt)
            u_centered = project_zero_com(u_tot, batch=batch, num_graphs=num_graphs)
            u_sq = torch.sum(u_centered ** 2, dim=-1)
            max_sq_g = torch.zeros((num_graphs,), dtype=work_dt, device=u_sq.device)
            max_sq_g.scatter_reduce_(0, batch, u_sq, reduce="amax", include_self=True)

            m_g = torch.sqrt(max_sq_g + 1e-12)
            if r_max_graph is not None:
                r_max = r_max_graph.detach().to(device=m_g.device, dtype=work_dt).clamp_min(1e-3)
            else:
                r_max = torch.full_like(m_g, self.max_disp_A)
            eta_g = (r_max / m_g) * torch.tanh(m_g / r_max)
            w_cart = u_centered * eta_g.index_select(0, batch).unsqueeze(-1)
        return w_cart.to(p_dtype)


class V34StressContractingStrainHead(StressConditionedTrustRegionStrainHead):
    """Stress-conditioned micro + secant strain head with per-graph detached trust radius `s_max_graph`."""

    def forward(
        self,
        pooled_s: torch.Tensor,
        cond_graph: torch.Tensor,
        pooled_0e2e: torch.Tensor,
        stress_coeff_6: torch.Tensor,
        stress_invariants_graph: torch.Tensor,
        fmax_pred_graph: torch.Tensor,
        delta_eps_prev: Optional[torch.Tensor] = None,
        stress_prev: Optional[torch.Tensor] = None,
        s_max_graph: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = pooled_s.shape[0]
        if B == 0:
            return torch.zeros((0, 3, 3), dtype=pooled_s.dtype, device=pooled_s.device)

        p_dtype = self.ctx_mlp[0].weight.dtype
        C = self.strain_channels
        TC = self.total_channels

        p_0e = pooled_0e2e[:, :C].to(p_dtype)
        p_2e = pooled_0e2e[:, C:].view(B, C, 5).to(p_dtype)

        s_coeff_gpa = (stress_coeff_6.to(torch.float32) * EV_PER_A3_TO_GPA).to(p_dtype)
        cat_0e = torch.cat([p_0e, s_coeff_gpa[:, :1]], dim=-1)
        cat_2e = torch.cat([p_2e, s_coeff_gpa[:, 1:].view(B, 1, 5)], dim=1)

        log_fmax = torch.log1p(fmax_pred_graph.to(torch.float32)).unsqueeze(-1).to(p_dtype)
        sc_in = torch.cat(
            [pooled_s.to(p_dtype), cond_graph.to(p_dtype), stress_invariants_graph.to(p_dtype), log_fmax],
            dim=-1,
        )
        ctx = self.ctx_mlp(sc_in)
        g_0e, b_0e, g_2e = ctx[:, :TC], ctx[:, TC : 2 * TC], ctx[:, 2 * TC :]

        mod_0e = cat_0e * (1.0 + g_0e) + b_0e
        mod_2e = (cat_2e * (1.0 + g_2e).unsqueeze(-1)).reshape(B, TC * 5)
        feat_0e2e = torch.cat([mod_0e, mod_2e], dim=-1)
        raw_coeff_6 = self.lin_strain_out(feat_0e2e)

        if self.enable_secant_memory and delta_eps_prev is not None and stress_prev is not None:
            work_sec_dt = torch.float64 if stress_coeff_6.dtype == torch.float64 else torch.float32
            with torch.amp.autocast("cuda", enabled=False):
                b_sym = self.sym_basis.to(work_sec_dt)
                deps1 = 0.5 * (delta_eps_prev.to(work_sec_dt) + delta_eps_prev.to(work_sec_dt).transpose(-1, -2))
                s1_gpa = 0.5 * (stress_prev.to(work_sec_dt) + stress_prev.to(work_sec_dt).transpose(-1, -2)) * EV_PER_A3_TO_GPA
                s2_gpa = torch.einsum("bc,cij->bij", stress_coeff_6.to(work_sec_dt) * EV_PER_A3_TO_GPA, b_sym)
                s2_gpa = 0.5 * (s2_gpa + s2_gpa.transpose(-1, -2))
                ds_21_gpa = s2_gpa - s1_gpa

                c_deps1 = torch.einsum("cij,bij->bc", b_sym, deps1 / 0.02).to(p_dtype)
                c_ds21 = torch.einsum("cij,bij->bc", b_sym, ds_21_gpa).to(p_dtype)
                c_s1 = torch.einsum("cij,bij->bc", b_sym, s1_gpa).to(p_dtype)

                dot_s2_s1 = torch.asinh(torch.sum((s2_gpa * s1_gpa).reshape(B, -1), dim=-1))
                curv_s = torch.asinh(torch.sum(((-ds_21_gpa) * deps1).reshape(B, -1), dim=-1) / 0.05)
                deps1_frob = torch.sqrt(torch.sum((deps1 * deps1).reshape(B, -1), dim=-1) + 1e-12)
                ds21_frob = torch.sqrt(torch.sum((ds_21_gpa * ds_21_gpa).reshape(B, -1), dim=-1) + 1e-12)
                sec_s_inv = torch.stack(
                    [
                        dot_s2_s1,
                        curv_s,
                        torch.log1p(deps1_frob / 0.01),
                        torch.log1p(ds21_frob / 0.50),
                    ],
                    dim=-1,
                ).to(p_dtype)

            CS = self.sec_strain_channels
            TSC = self.total_sec_channels
            sec_0e = torch.cat(
                [p_0e[:, :CS], c_deps1[:, :1], c_ds21[:, :1], s_coeff_gpa[:, :1], c_s1[:, :1]],
                dim=-1,
            )
            sec_2e = torch.cat(
                [
                    p_2e[:, :CS, :],
                    c_deps1[:, 1:].view(B, 1, 5),
                    c_ds21[:, 1:].view(B, 1, 5),
                    s_coeff_gpa[:, 1:].view(B, 1, 5),
                    c_s1[:, 1:].view(B, 1, 5),
                ],
                dim=1,
            )
            sec_ctx = self.sec_ctx_mlp(torch.cat([sc_in, sec_s_inv], dim=-1))
            sg_0e, sb_0e, sg_2e = sec_ctx[:, :TSC], sec_ctx[:, TSC : 2 * TSC], sec_ctx[:, 2 * TSC :]
            smod_0e = sec_0e * (1.0 + sg_0e) + sb_0e
            smod_2e = (sec_2e * (1.0 + sg_2e).unsqueeze(-1)).reshape(B, TSC * 5)
            raw_coeff_6 = raw_coeff_6 + self.sec_strain_out(torch.cat([smod_0e, smod_2e], dim=-1))

        work_dt = torch.float64 if raw_coeff_6.dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            raw_strain = torch.einsum("bc,cij->bij", raw_coeff_6.to(work_dt), self.sym_basis.to(work_dt))
            raw_strain = 0.5 * (raw_strain + raw_strain.transpose(-1, -2))

            frob = torch.sqrt(torch.sum(raw_strain.reshape(B, -1) ** 2, dim=-1) + 1e-12)
            if s_max_graph is not None:
                s_max = s_max_graph.detach().to(device=frob.device, dtype=work_dt).clamp_min(1e-4)
            else:
                s_max = torch.full_like(frob, self.max_strain)
            scale_b = ((s_max / frob) * torch.tanh(frob / s_max)).view(B, 1, 1)
            out_strain = raw_strain * scale_b
        return out_strain.to(p_dtype)


class V34UnifiedFlowSecantModel(V30MicroRefinerModel):
    """Single-Backbone (`46.59M`) Unified Dual-Scale Flow-Secant Crystal Relaxer serving both `K=2` and `K=4`."""

    ZERO_INIT_SOUP_PREFIXES: Tuple[str, ...] = (
        "pass1_cond_mlp.2.",
        "micro_x_head.lin_disp_out.",
        "micro_x_head.sec_disp_out.",
        "micro_strain_head.lin_strain_out.",
        "micro_strain_head.sec_strain_out.",
        "edge_spring_head.out_proj.",
        "edge_spring_head.sec_out_proj.",
    )

    def __init__(
        self,
        *args: Any,
        r_x_min_A: float = 0.15,
        r_x_max_A: float = 0.50,
        f_scale_eV_A: float = 0.30,
        r_eps_min: float = 0.02,
        r_eps_max: float = 0.10,
        s_scale_gpa: float = 2.50,
        enable_edge_spring: bool = True,
        enable_secant_memory: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs["enable_edge_spring"] = bool(enable_edge_spring)
        kwargs["enable_secant_memory"] = bool(enable_secant_memory)
        kwargs.setdefault("max_disp_A", float(r_x_max_A))
        kwargs.setdefault("max_strain", float(r_eps_max))
        super().__init__(*args, **kwargs)

        self.r_x_min_A = float(r_x_min_A)
        self.r_x_max_A = float(r_x_max_A)
        self.f_scale_eV_A = float(f_scale_eV_A)
        self.r_eps_min = float(r_eps_min)
        self.r_eps_max = float(r_eps_max)
        self.s_scale_gpa = float(s_scale_gpa)

        vec_ch = self.hidden_irreps.count("1o") if self.hidden_irreps.count("1o") > 0 else 96
        str_ch = self.hidden_irreps.count("2e") if self.hidden_irreps.count("2e") > 0 else 64

        # Replace fixed-radius micro heads with per-graph force/stress-contracting subclasses (identical param keys!)
        self.micro_x_head = V34ForceContractingXHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            vec_channels=vec_ch,
            max_disp_A=self.r_x_max_A,
            enable_secant_memory=self.enable_secant_memory,
            sec_vec_channels=min(32, vec_ch),
        )
        self.micro_strain_head = V34StressContractingStrainHead(
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            strain_channels=str_ch,
            max_strain=self.r_eps_max,
            enable_secant_memory=self.enable_secant_memory,
            sec_strain_channels=min(16, str_ch),
        )

        # Coarse Macro DirectHeads (warm-started 100% from V2.7 C2; active on pass_id == 0)
        self.velocity_x_head = DirectVelocityXHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            vec_channels=vec_ch,
        )
        self.strain_head = DirectStrainVelocityHead(
            hidden_irreps=self.hidden_irreps,
            scalar_dim=self.scalar_dim,
            cond_dim=self.cond_dim,
            strain_channels=str_ch,
        )

        # Lambda-aware Pass-1 conditioning adapter (`0` at Step 0; modulates all 6 AdaLN blocks on pass_id == 1)
        self.pass1_cond_mlp = nn.Sequential(
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        with torch.no_grad():
            self.pass1_cond_mlp[2].weight.zero_()
            self.pass1_cond_mlp[2].bias.zero_()

    def zero_init_micro_and_pass1_outputs(self) -> None:
        """Zeroes ONLY the single final output projection of each micro/spring/secant branch + `pass1_cond_mlp[2]`
        so Step 0 matches `V2.7 C2` bit-for-bit with zero `0*0` dead-MLP saddles."""
        with torch.no_grad():
            self.pass1_cond_mlp[2].weight.zero_()
            self.pass1_cond_mlp[2].bias.zero_()
            self.micro_x_head.lin_disp_out.weight.zero_()
            if hasattr(self.micro_x_head, "sec_disp_out"):
                self.micro_x_head.sec_disp_out.weight.zero_()
            self.micro_strain_head.lin_strain_out.weight.zero_()
            if hasattr(self.micro_strain_head, "sec_strain_out"):
                self.micro_strain_head.sec_strain_out.weight.zero_()
            if self.edge_spring_head is not None:
                self.edge_spring_head.out_proj.weight.zero_()
                self.edge_spring_head.out_proj.bias.zero_()
                if hasattr(self.edge_spring_head, "sec_out_proj"):
                    self.edge_spring_head.sec_out_proj.weight.zero_()
                    self.edge_spring_head.sec_out_proj.bias.zero_()

    def warm_start_from_v27_and_v32(
        self,
        v27_ckpt_path: Union[str, Path],
        v32_ckpt_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, int]:
        """Bit-exact Step-0 warm-start:
        1. Loads `6L` trunk + `AdaLN` + `DirectHeads` + `aux_energy_head` 100% from `v27_ckpt_path` (`V2.7 C2`);
        2. Loads `force_distill_head` & `stress_distill_head` (un-zeroed!) + inner micro/spring/secant MLPs from `v32_ckpt_path`;
        3. Zero-initializes ONLY the 6 final micro/spring/secant output projections + `pass1_cond_mlp[2]`."""
        def _extract_clean_sd(p: Union[str, Path]) -> Dict[str, torch.Tensor]:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            raw = (
                payload.get("ema_state_dict")
                or payload.get("model_state_dict")
                or payload.get("state_dict")
                or payload
            )
            return {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in raw.items()
                if k != "n_averaged" and ".tp." not in k and not k.endswith("species_cov_radii")
            }

        sd_v27 = _extract_clean_sd(v27_ckpt_path)
        own_sd = self.state_dict()
        merged: Dict[str, torch.Tensor] = {}

        n_from_v27 = 0
        for k, v in sd_v27.items():
            if k in own_sd and own_sd[k].shape == v.shape:
                merged[k] = v
                n_from_v27 += 1
        # Map ProphetFlowModel's `z2species` buffer alias to V30MicroRefinerModel's `z_to_species_lut`
        if (
            "z_to_species_lut" not in merged
            and "z2species" in sd_v27
            and "z_to_species_lut" in own_sd
            and sd_v27["z2species"].shape == own_sd["z_to_species_lut"].shape
        ):
            merged["z_to_species_lut"] = sd_v27["z2species"]
            n_from_v27 += 1

        n_from_v32 = 0
        if v32_ckpt_path is not None and Path(v32_ckpt_path).is_file():
            sd_v32 = _extract_clean_sd(v32_ckpt_path)
            v32_prefixes = (
                "force_distill_head.",
                "stress_distill_head.",
                "micro_x_head.",
                "micro_strain_head.",
                "edge_spring_head.",
            )
            for k, v in sd_v32.items():
                if (k.startswith(v32_prefixes) or (k == "z_to_species_lut" and k not in merged)) and k in own_sd and own_sd[k].shape == v.shape:
                    merged[k] = v
                    n_from_v32 += 1

        missing, unexpected = self.load_state_dict(merged, strict=False)
        allowed_missing_prefixes = ("pass1_cond_mlp.",)
        bad_missing = [
            k
            for k in missing
            if ".tp." not in k
            and k not in ("species_cov_radii", "z_to_species_lut")
            and not k.startswith(allowed_missing_prefixes)
            and not (v32_ckpt_path is None and k.startswith(("force_distill_head.", "stress_distill_head.", "micro_x_head.", "micro_strain_head.", "edge_spring_head.")))
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Unexpected key mismatch in V34UnifiedFlowSecantModel warm-start: missing={bad_missing}, unexpected={unexpected}"
            )
        self.zero_init_micro_and_pass1_outputs()
        return {"loaded_from_v27": n_from_v27, "loaded_from_v32": n_from_v32}

    def load_state_dict_compat(
        self,
        state_dict: Dict[str, torch.Tensor],
        use_kernel: Optional[bool] = None,
    ) -> Tuple[List[str], List[str]]:
        """Loads a saved V3.4 state_dict cleanly across GPU (`use_kernel=True`) and CPU (`e3nn`)."""
        eff_kernel = self.use_kernel if use_kernel is None else bool(use_kernel)
        filtered = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
            if k != "n_averaged" and ".tp." not in k and k != "species_cov_radii"
        }
        if eff_kernel:
            res = self.load_state_dict(filtered, strict=True)
            return list(res.missing_keys), list(res.unexpected_keys)
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        bad_missing = [k for k in missing if ".tp." not in k and k != "species_cov_radii"]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"State dict mismatch in V34UnifiedFlowSecantModel: missing={bad_missing}, unexpected={unexpected}"
            )
        return list(missing), list(unexpected)

    @classmethod
    def from_pretrained_prophet(
        cls,
        ckpt_path: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        n_layers: int = 6,
        cond_dim: int = 256,
        r_x_min_A: float = 0.15,
        r_x_max_A: float = 0.50,
        f_scale_eV_A: float = 0.30,
        r_eps_min: float = 0.02,
        r_eps_max: float = 0.10,
        s_scale_gpa: float = 2.50,
        enable_edge_spring: bool = True,
        edge_spring_cutoff: float = 4.5,
        edge_spring_hidden_dim: int = 128,
        enable_secant_memory: bool = True,
        use_kernel: Optional[bool] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "V34UnifiedFlowSecantModel":
        with open(ckpt_path, "rb") as f:
            cfg = json.loads(f.readline().decode())
        atomic_nums = [int(z) for z in cfg["atomic_numbers"]]
        atom_energies = [float(cfg["atom_energies"][str(z)]) for z in atomic_nums]

        if device is not None and torch.device(device).type != "cuda":
            eff_kernel = False
        elif not torch.cuda.is_available():
            eff_kernel = False
        elif use_kernel is None:
            eff_kernel = True
        else:
            eff_kernel = bool(use_kernel)

        model = cls(
            n_species=len(atomic_nums),
            lmax=int(cfg["lmax"]),
            hidden_irreps=cfg["hidden_irreps"],
            n_layers=n_layers,
            cutoffs=cfg["cutoffs"],
            radial_basis_size=int(cfg["radial_basis_size"]),
            radial_mlp_size=int(cfg["radial_mlp_size"]),
            radial_mlp_layers=int(cfg["radial_mlp_layers"]),
            radial_polynomial_p=float(cfg["radial_polynomial_p"]),
            mlp_init_scale=float(cfg["mlp_init_scale"]),
            index_weights=bool(cfg["index_weights"]),
            layer_norm=bool(cfg["layer_norm"]),
            shift=float(cfg["shift"]),
            scale=float(cfg["scale"]),
            avg_n_neighbors=float(cfg["avg_n_neighbors"]),
            atom_energies=atom_energies,
            atomic_numbers=atomic_nums,
            use_kernel=eff_kernel,
            model_name=cfg.get("model_name", "prophet-06"),
            cond_dim=cond_dim,
            r_x_min_A=r_x_min_A,
            r_x_max_A=r_x_max_A,
            f_scale_eV_A=f_scale_eV_A,
            r_eps_min=r_eps_min,
            r_eps_max=r_eps_max,
            s_scale_gpa=s_scale_gpa,
            enable_edge_spring=enable_edge_spring,
            edge_spring_cutoff=edge_spring_cutoff,
            edge_spring_hidden_dim=edge_spring_hidden_dim,
            enable_secant_memory=enable_secant_memory,
        )
        model.load_pretrained_prophet_weights(ckpt_path)
        if device is not None:
            model = model.to(device)
        return model

    def _compute_contracting_trust_radii(
        self,
        pred_forces: torch.Tensor,
        pred_stress: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes detached O(3) x T^3 x S_N x 2x2x2-Supercell invariant `(r_x_b, r_eps_b)`."""
        if num_graphs == 0:
            empty = torch.zeros((0,), dtype=torch.float32, device=pred_forces.device)
            return empty, empty
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            counts_b = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(torch.float32)
            f_sq = torch.sum(pred_forces.detach().to(torch.float32) ** 2, dim=-1) + 1e-12
            f_p6_sum = torch.zeros((num_graphs,), dtype=torch.float32, device=pred_forces.device)
            f_p6_sum.index_add_(0, batch, f_sq.pow(3))
            f_p6_b = (f_p6_sum / counts_b).pow(1.0 / 6.0)

            s_gpa = 0.5 * (pred_stress.detach().to(torch.float32) + pred_stress.detach().to(torch.float32).transpose(-1, -2)) * EV_PER_A3_TO_GPA
            s_rms_gpa_b = torch.sqrt(torch.sum(s_gpa.reshape(num_graphs, 9) ** 2, dim=-1) / 3.0 + 1e-12)

            r_x_b = self.r_x_min_A + (self.r_x_max_A - self.r_x_min_A) * torch.tanh(
                f_p6_b / max(self.f_scale_eV_A, 1e-4)
            )
            r_eps_b = self.r_eps_min + (self.r_eps_max - self.r_eps_min) * torch.tanh(
                s_rms_gpa_b / max(self.s_scale_gpa, 1e-4)
            )
        return r_x_b, r_eps_b

    def forward(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        lam: Union[float, torch.Tensor] = 1.0,
        pass_id: Union[int, torch.Tensor] = 0,
        return_hidden: bool = False,
        edge_index: Optional[torch.Tensor] = None,
        edge_shifts: Optional[torch.Tensor] = None,
        secant_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Unified dual-scale forward pass (`0` teacher calls, `0` autograd calls)."""
        N = species.shape[0]
        B = cell.shape[0]
        in_dtype = frac_coords.dtype
        p_dtype = self.node_z_emb_fn1.weight.dtype

        if not torch.is_tensor(lam):
            lam_tensor = torch.full((B,), float(lam), dtype=p_dtype, device=cell.device)
        else:
            lam_tensor = lam.to(device=cell.device, dtype=p_dtype).view(B)

        if not torch.is_tensor(pass_id):
            pass_t = torch.full((B,), float(int(pass_id)), dtype=torch.float32, device=cell.device)
        else:
            pass_t = pass_id.to(device=cell.device, dtype=torch.float32).view(B)
        pass_t = torch.clamp(pass_t, min=0.0, max=1.0)
        macro_active_b = (1.0 - pass_t).detach()  # 1.0 on Pass 0, 0.0 on Pass 1

        with torch.amp.autocast("cuda", enabled=False):
            if edge_index is None or edge_shifts is None:
                edge_index, edge_shifts, displacements = build_pbc_radius_graph(
                    frac_coords=frac_coords,
                    cell=cell,
                    batch=batch,
                    cutoff=self.max_cutoff,
                    num_graphs=B,
                )
            else:
                work_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
                df_diff = (
                    frac_coords.to(work_dt).index_select(0, edge_index[0])
                    - frac_coords.to(work_dt).index_select(0, edge_index[1])
                    + edge_shifts.to(work_dt)
                )
                edge_cells = cell.to(work_dt).index_select(0, batch.index_select(0, edge_index[1]))
                displacements = torch.bmm(df_diff.unsqueeze(-2), edge_cells).squeeze(-2).to(in_dtype)

            senders, receivers = edge_index[0], edge_index[1]
            disp_f32 = displacements.to(torch.float64 if in_dtype == torch.float64 else torch.float32)
            edge_distance_f32 = torch.linalg.norm(disp_f32, ord=2, dim=-1)
            medge_masks = [edge_distance_f32 < c for c in self.cutoffs]
            sh = o3.spherical_harmonics(
                self.sh_irreps,
                disp_f32,
                normalize=True,
                normalization="component",
            ).to(p_dtype)

        edge_distance = edge_distance_f32.to(p_dtype)
        node_z1 = self.node_z_emb_fn1(species)
        node_z2 = self.node_z_emb_fn2(species)

        multi_scalars = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_distance[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj1[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            msg = node_z1[s_m] * edge_radial * edge_env
            msg_aggr = scatter(msg, r_m, dim=0, dim_size=N).to(node_z1.dtype)
            multi_scalars.append(msg_aggr)

        node_scalars = self.mc_proj(torch.cat(multi_scalars, dim=-1))
        node_scalars = self.update_mlp(torch.cat([node_z2, node_scalars], dim=-1))

        cond_base = self.completion_embedder(lam_tensor)  # (B, cond_dim)
        cond_p1_delta = self.pass1_cond_mlp(cond_base)  # (B, cond_dim), exact 0 at Step 0
        cond_graph = cond_base + pass_t.to(cond_base.dtype).unsqueeze(-1) * cond_p1_delta
        cond_node = cond_graph.index_select(0, batch)
        node_scalars = node_scalars + self.init_cond_proj(cond_node)

        multi_edge_scalars = []
        medge_envelopes = []
        for i, c in enumerate(self.cutoffs):
            m = medge_masks[i]
            s_m, r_m = senders[m], receivers[m]
            ed = edge_distance[m]
            if self.model_name == "prophet-06":
                edge_radial = self.edge_radial_fn[i](ed)
            else:
                edge_radial = bessel_basis(ed, self.radial_basis_size, c)
            edge_radial = self.rbf_proj2[i](edge_radial)
            edge_env = polynomial_cutoff(ed, c, p=self.radial_polynomial_p).unsqueeze(-1)
            es = (node_scalars[s_m] + node_scalars[r_m]) * edge_radial * edge_env
            multi_edge_scalars.append(es)
            medge_envelopes.append(edge_env)

        hidden_dict: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        node_irreps: Optional[torch.Tensor] = None
        for l_idx, block in enumerate(self.layers):
            node_scalars, node_irreps = block(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                species=species,
                sh=sh,
                multi_edge_scalars=multi_edge_scalars,
                senders=senders,
                receivers=receivers,
                medge_masks=medge_masks,
                medge_envelopes=medge_envelopes,
            )
            if return_hidden:
                hidden_dict[l_idx] = (node_scalars, node_irreps)

        assert node_irreps is not None

        # Coarse Macro DirectHeads (only evaluated when at least one graph has pass_id < 1.0!)
        has_macro = B > 0 and bool((macro_active_b > 1e-6).any())
        if has_macro:
            w_macro_x = self.velocity_x_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )
            w_macro_eps = self.strain_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )
        else:
            w_macro_x = None
            w_macro_eps = None

        step_dt = torch.float64 if in_dtype == torch.float64 else torch.float32
        with torch.amp.autocast("cuda", enabled=False):
            pred_forces, force_gated_1o, s_ffn = self.force_distill_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )
            pred_stress, stress_coeff_6, pooled_0e2e, pooled_s = self.stress_distill_head(
                node_scalars=node_scalars,
                node_irreps=node_irreps,
                cond_node=cond_node,
                batch=batch,
                num_graphs=B,
            )

            r_x_b, r_eps_b = self._compute_contracting_trust_radii(
                pred_forces=pred_forces, pred_stress=pred_stress, batch=batch, num_graphs=B
            )

            delta_u_prev = secant_state.get("delta_u_prev", None) if secant_state is not None else None
            forces_prev = secant_state.get("forces_prev", None) if secant_state is not None else None
            delta_eps_prev = secant_state.get("delta_eps_prev", None) if secant_state is not None else None
            stress_prev = secant_state.get("stress_prev", None) if secant_state is not None else None

            prev_displacements: Optional[torch.Tensor] = None
            if (
                self.enable_secant_memory
                and secant_state is not None
                and secant_state.get("delta_f_prev", None) is not None
                and secant_state.get("cell_prev", None) is not None
            ):
                if senders.numel() > 0:
                    # NOTE: `build_pbc_radius_graph` returns `edge_shifts` in the input `frac_coords` sheet
                    # (`s_eff = shifts_grid + k_wrap[recv] - k_wrap[send]`), so subtracting `delta_f_prev` directly
                    # from `frac_coords.detach()` is exact across BOTH wrapped and unwrapped PBC boundary crossings!
                    f_prev_aligned = frac_coords.detach().to(step_dt) - secant_state["delta_f_prev"].to(step_dt)
                    df_prev_e = (
                        f_prev_aligned.index_select(0, senders)
                        - f_prev_aligned.index_select(0, receivers)
                        + edge_shifts.detach().to(step_dt)
                    )
                    edge_cells_prev = secant_state["cell_prev"].to(step_dt).index_select(
                        0, batch.index_select(0, receivers)
                    )
                    prev_displacements = torch.bmm(df_prev_e.unsqueeze(-2), edge_cells_prev).squeeze(-2)
                else:
                    prev_displacements = torch.zeros((0, 3), dtype=step_dt, device=cell.device)

            delta_u_edge: Optional[torch.Tensor] = None
            if self.edge_spring_head is not None:
                max_idx = int(np.argmax(self.cutoffs))
                m_max = medge_masks[max_idx]
                if bool(m_max.all()):
                    es_full = multi_edge_scalars[max_idx]
                else:
                    es_full = torch.zeros(
                        (senders.numel(), self.scalar_dim),
                        dtype=multi_edge_scalars[max_idx].dtype,
                        device=senders.device,
                    )
                    es_full[m_max] = multi_edge_scalars[max_idx]
                atom_cov = self.species_cov_radii.index_select(0, species.long())
                delta_u_edge = self.edge_spring_head(
                    s_ffn=s_ffn,
                    cond_node=cond_node,
                    pred_forces=pred_forces,
                    senders=senders,
                    receivers=receivers,
                    displacements=displacements,
                    edge_scalars_full=es_full,
                    atom_cov_radii=atom_cov,
                    num_nodes=N,
                    prev_displacements=prev_displacements,
                    delta_u_prev=delta_u_prev,
                    forces_prev=forces_prev,
                )

            stress_gpa = pred_stress.to(torch.float32) * EV_PER_A3_TO_GPA
            frob_s_gpa = torch.sqrt(torch.sum(stress_gpa.reshape(B, -1) ** 2, dim=-1) + 1e-12)
            tr_s_gpa = torch.diagonal(stress_gpa, dim1=-2, dim2=-1).sum(dim=-1) / 3.0
            stress_invariants_graph = torch.stack([torch.log1p(frob_s_gpa), tr_s_gpa], dim=-1)

            f_atom_mag = torch.sqrt(torch.sum(pred_forces.to(torch.float32) ** 2, dim=-1) + 1e-12)
            fmax_pred_graph = torch.zeros((B,), dtype=torch.float32, device=cell.device)
            if N > 0 and B > 0:
                fmax_pred_graph.scatter_reduce_(0, batch, f_atom_mag, reduce="amax", include_self=True)

            w_micro_x = self.micro_x_head(
                s_ffn=s_ffn,
                node_irreps=node_irreps,
                cond_node=cond_node,
                pred_forces=pred_forces,
                force_gated_1o=force_gated_1o,
                stress_invariants_graph=stress_invariants_graph,
                batch=batch,
                num_graphs=B,
                delta_u_edge=delta_u_edge,
                delta_u_prev=delta_u_prev,
                forces_prev=forces_prev,
                r_max_graph=r_x_b,
            ).to(step_dt)

            w_micro_eps = self.micro_strain_head(
                pooled_s=pooled_s,
                cond_graph=cond_graph,
                pooled_0e2e=pooled_0e2e,
                stress_coeff_6=stress_coeff_6,
                stress_invariants_graph=stress_invariants_graph,
                fmax_pred_graph=fmax_pred_graph,
                delta_eps_prev=delta_eps_prev,
                stress_prev=stress_prev,
                s_max_graph=r_eps_b,
            ).to(step_dt)

            if w_macro_x is not None and w_macro_eps is not None:
                mac_atom = macro_active_b.to(step_dt).index_select(0, batch).unsqueeze(-1)
                mac_graph = macro_active_b.to(step_dt).view(B, 1, 1)
                w_cart = mac_atom * w_macro_x.to(step_dt) + w_micro_x
                w_strain = mac_graph * w_macro_eps.to(step_dt) + w_micro_eps
            else:
                w_cart = w_micro_x
                w_strain = w_micro_eps

            aux_e = self.aux_energy_head(
                node_scalars=node_scalars,
                species=species,
                batch=batch,
                num_graphs=B,
            ).to(step_dt)

            frac_in_step = frac_coords.to(step_dt)
            cell_in_step = cell.to(step_dt)
            lam_step = lam_tensor.to(step_dt)
            frac_next_unwrap = step_fractional_coords(
                frac_coords=frac_in_step,
                w_cart=w_cart,
                cell=cell_in_step,
                lam=lam_step,
                batch=batch,
                num_graphs=B,
                wrap=False,
            )
            frac_next = mod_unit_interval(frac_next_unwrap).to(in_dtype)
            cell_next = exp_strain_step(
                cell=cell_in_step,
                w_strain=w_strain,
                lam=lam_step,
            ).to(in_dtype)

            lam_atom = lam_step.index_select(0, batch).unsqueeze(-1) if N > 0 else torch.zeros((0, 1), dtype=step_dt, device=cell.device)
            w_cart_zero = project_zero_com(w_cart, batch=batch, num_graphs=B)
            next_secant_state: Dict[str, torch.Tensor] = {
                "delta_f_prev": (frac_next_unwrap - frac_in_step).detach(),
                "cell_prev": cell_in_step.detach(),
                "delta_u_prev": (lam_atom * w_cart_zero).detach(),
                "forces_prev": pred_forces.detach().to(step_dt),
                "delta_eps_prev": (lam_step.view(B, 1, 1) * w_strain).detach(),
                "stress_prev": pred_stress.detach().to(step_dt),
            }

            frac_next_unwrap = frac_next_unwrap.to(in_dtype)
            w_cart = w_cart.to(in_dtype)
            w_strain = w_strain.to(in_dtype)
            aux_e = aux_e.to(in_dtype)

        out: Dict[str, Any] = {
            "w_cart": w_cart,
            "w_strain": w_strain,
            "frac_next": frac_next,
            "frac_next_unwrap": frac_next_unwrap,
            "cell_next": cell_next,
            "pred_forces": pred_forces.to(in_dtype),
            "pred_stress": pred_stress.to(in_dtype),
            "aux_energy_per_atom": aux_e,
            "secant_state": next_secant_state,
            "trust_r_x_A": r_x_b,
            "trust_r_eps": r_eps_b,
        }
        if return_hidden:
            out["hidden"] = hidden_dict
        return out

    @torch.no_grad()
    def rollout_steps(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        total_steps: int = 4,
    ) -> Dict[str, Any]:
        """Pure-student unified rollout (`0` Teacher FIRE steps!):
        - `total_steps == 1`: `pass_id=0, lam=1.0`
        - `total_steps == 2` (`V3.4a`): `pass_id=0: (0.5, None) -> (1.0, s1)`
        - `total_steps == 4` (`V3.4b`): `(pass_id=0: 0.5 -> 1.0) + (pass_id=1: 0.5 [sec=None reset!] -> 1.0)`."""
        B = cell.shape[0]
        K = int(total_steps)
        if K not in (1, 2, 4):
            raise ValueError(f"V34UnifiedFlowSecantModel supports total_steps in (1, 2, 4), got {K}")

        cur_f = frac_coords
        cur_c = cell
        last_out: Optional[Dict[str, Any]] = None

        if K == 1:
            lam_1 = torch.ones((B,), dtype=torch.float32, device=cell.device)
            return self.forward(species=species, frac_coords=cur_f, cell=cur_c, batch=batch, lam=lam_1, pass_id=0)

        # Pass 0 (`K >= 2`): coarse + secant jump (`0.5 -> 1.0`)
        lam_half = torch.full((B,), 0.5, dtype=torch.float32, device=cell.device)
        lam_one = torch.ones((B,), dtype=torch.float32, device=cell.device)
        out1 = self.forward(
            species=species, frac_coords=cur_f, cell=cur_c, batch=batch, lam=lam_half, pass_id=0, secant_state=None
        )
        out2 = self.forward(
            species=species,
            frac_coords=out1["frac_next"],
            cell=out1["cell_next"],
            batch=batch,
            lam=lam_one,
            pass_id=0,
            secant_state=out1["secant_state"],
        )
        if K == 2:
            return out2

        # Pass 1 (`K == 4`): fine secant polish (`0.5 -> 1.0` on SAME weights, resetting `secant_state=None` at Step 3!)
        out3 = self.forward(
            species=species,
            frac_coords=out2["frac_next"],
            cell=out2["cell_next"],
            batch=batch,
            lam=lam_half,
            pass_id=1,
            secant_state=None,
        )
        out4 = self.forward(
            species=species,
            frac_coords=out3["frac_next"],
            cell=out3["cell_next"],
            batch=batch,
            lam=lam_one,
            pass_id=1,
            secant_state=out3["secant_state"],
        )
        last_out = out4
        return last_out
