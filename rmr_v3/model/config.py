from __future__ import annotations

from dataclasses import dataclass, fields
import math
import warnings
from typing import Any

def _softplus_inverse(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-8)))

def _deep_tuple(val: Any) -> Any:
    return tuple(_deep_tuple(x) for x in val) if isinstance(val, (list, tuple)) else val

def _require_positive(name: str, val: float) -> None:
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val}")

def _require_non_negative(name: str, val: float) -> None:
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}")

def _require_unit_interval(name: str, val: float) -> None:
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")

@dataclass
class RMRv3Config:
    # Fine grid / carrier
    output_stride: int = 4
    feature_width: int = 32
    backbone_name: str = "mobilenetv4_conv_small_050.e3000_r224_in1k"
    pretrained: bool = True
    backbone_lr_scale: float = 0.1
    backbone_stride_mode: str = "standard"  # "standard" | "split_s8_s16" | "dilated_os8" | "os8_hdc"
    backbone_max_stage2_blocks: int = 0
    csf_block_stride: int = 16
    csf_use_hdc: bool = True
    use_sd_fuse: bool = True; sd_fuse_reduction: int = 4; hsi_center_subpixel: bool = True; use_toca: bool = False; norm_type: str = "gn"
    use_c2_phase_guidance: bool = False; ler_use_persp_prior: bool = False
    init_m0: float = 0.015763  # Canonical Stride-4 cell density m0^{(4)} (heads scale by 1/4 for subpixel_stride2)
    max_trainable_params: int = 105000

    subpixel_stride2: bool = False
    head_blocks: int = 1
    head_type: str = "standard"
    fine_head_dilations: tuple[int, ...] = (1, 2)
    fine_head_use_film: bool = True
    subpixel_dm: bool = False
    subpixel_kernel_size: int = 3
    # Neck
    neck_type: str = "additive"  # "additive" | "aspp_lite" | "hdc_lite" | "sfi_lite" | "lfi_s2" | "rep_weighted" | "rep_aspp_lite" | "bifpn_lite" | "rlk_hdc" | "pafpn_binorm" | "pconv_fpn"
    context_dilations: tuple[int, ...] = (1, 2, 3)
    use_aspp_gap: bool = True
    aspp_dilations: tuple[int, ...] = (1, 3, 6)
    hdc_dilations: tuple[int, ...] = (1, 2, 3)
    use_fast_norm_fusion: bool = True
    aspp_gap_mode: str = "add"
    hdc_p4_fusion_mode: str = "add"
    ref4_no_gn2: bool = False
    sfi_norm_free_hf: bool = False
    sfi_use_hdc_proj: bool = False
    sfi_hdc_proj_groups: int = 2
    sfi_use_laplacian: bool = True
    sfi_use_selective_gate: bool = True
    sfi_use_hdc: bool = True
    sfi_decomp_mode: str = "laplacian"
    sfi_gate_mode: str = "selective"
    sfi_hf_norm_mode: str = "none"
    sfi_hf_gate_mode: str = "coupled"
    sfi_hf_act_mode: str = "tanh"
    sfi_pad_aware_laplacian: bool = False
    lfi_s2_width: int = 16
    pgr_row_stat_mode: str = "mean_max"
    # Region dictionary
    region_sizes_px: tuple[int, ...] = (32, 64, 128)
    region_overlap: float = 0.5
    include_full_image: bool = False
    # Dynamic Perspective Windows (DPW)
    dynamic_perspective_windows: bool = False
    dpw_min_scale_ratio: float = 0.5
    dpw_horizon_pos: float = 0.1
    dpw_tilt_levels: int = 5
    # Solver
    enable_solver: bool = True
    iterations: int = 2
    omega: float = 1.0
    residual_clip: float = 0.0
    eps: float = 1e-6
    detach_y0_for_solver: bool = False
    learned_solver_steps: bool = False
    morozov_gamma_max: float = 1.0
    # Head Architecture Types
    fine_carrier_type: str = "standard"
    regional_head_type: str = "probabilistic"
    ebgb_lambda_hurdle: float = 1.0
    # Negative-Binomial regional uncertainty
    dispersion_init: float = 50.0
    dispersion_min: float = 0.5
    dispersion_max: float = 500.0
    # Reliability: "nb_rate_variance" | "snr" | "hybrid_hurdle" (RMR-v14)
    reliability_mode: str = "nb_rate_variance"
    reliability_rate_std_floor: float = 0.01
    reliability_weight_min: float = 0.25
    reliability_weight_max: float = 4.0
    normalize_reliability_within_scale: bool = True
    # Registered clean-causal variant
    detach_region_mean_in_solver: bool = True
    detach_reliability_in_solver: bool = True
    uniform_reliability: bool = False
    # V4 candidate switches
    native_scale_pooling: bool = False
    regional_feature_stats: str = "mean"
    region_head_hidden: int = 48
    enable_regional_head: bool = True
    # Hurdle NB head
    hurdle_head: bool = False
    hurdle_gating_mode: str = "occupancy"
    tv_lambda: float = 0.0
    ema_decay: float = 0.0
    temp_softplus: bool = False
    head_activation: str = "softplus"

    # Solver update rule
    solver_mode: str = "additive"
    rn_trust_alpha: float = 0.15
    rn_trust_alpha_up: float | None = None
    rn_iterations: int = 1
    mcbpro_deficit_seeding: bool = True
    mcbpro_valley_power: float = 2.0
    mcbpro_reg_threshold: float = 0.001
    mcbpro_tau_count_null: float = 0.0
    mcbpro_feat_energy_weight: float = 0.25
    mcbpro_contrast_kernel: int = 15
    mcbpro_dense_threshold: float = 2.0
    mcbpro_soft_margin_gating: bool = False
    mcbpro_dense_clamp_min: float = 1.0
    mcbpro_noise_floor: float = 0.2
    mcbpro_peak_kernel_size: int = 7
    mcbpro_conservative_scaling: bool = False
    tau_peak: float = 0.05
    ratio_clamp_max: float = 25.0
    density_gate_rho: float = 0.02
    density_gate_floor: float = 0.02
    tv_type: str = "laplacian"
    tv_eps_c: float = 0.1
    # MC-BPRO, PC-BPRO & DSR-FW Solvers
    pc_tau_noise: float = 0.02
    pc_tau_peak: float = 0.05
    ratio_clamp_min: float = 0.2
    dsr_fw_power: float = 4.0
    dsr_fw_unit_mass: bool = False
    dsr_fw_tau_z_floor: Any = "auto"
    dsr_fw_max_spike_mass: float = 1.5
    dsr_fw_morozov_tol: float = 0.0
    dsr_fw_morozov_gamma: float = 0.0
    use_coord_attn: bool = False
    use_micro_coord_attn: bool = False

    # Proximal L1-Soft-Thresholding
    proximal_tau: float = 0.0
    proximal_mode: str = "soft"
    proximal_mu: float = 3.0

    # RMR-v30: Anscombe Variance-Stabilizing SIRT & Density-Conditioned Spatial Resolution
    use_anscombe_sirt: bool = False
    anscombe_c: float = 0.375
    adaptive_tau: bool = False
    adaptive_tau_rho0: float = 0.05

    # RMR-v31: Sub-50 MAE Dual-Lattice, Density-Gated Anscombe & Anisotropic SIRT
    anisotropic_diffusion: bool = False
    pm_kappa: float = 0.05
    density_gated_anscombe: bool = False
    anscombe_tau_dense: float = 0.08
    area_normalized_adjoint: bool = False

    # RMR-v32: Continuous Perspective Carrier Modulation & Non-Saturating Floor Subtraction
    use_cpcm: bool = False
    cpcm_hidden: int = 8
    floor_tau: float = 0.0

    # RMR-v33 (Hypothesis H7/H8): Resonant Carrier Adjoint & Anscombe Morozov (0 params)
    resonant_adjoint: bool = False
    resonant_adjoint_lambda: float = 0.5
    anscombe_morozov: bool = False
    crest_discovery_flux: bool = False
    crest_kappa_0: float = 2.0
    crest_eps_seed: float = 0.005
    asymmetric_morozov: bool = False
    morozov_gamma_under: float = 0.20
    morozov_rho: float = 0.30
    morozov_rho_cap: float = 0.0

    # Perspective-Adaptive Regional Kernels (PARK - RMR-v33)
    use_park: bool = False
    park_mode: str = "pcat"
    park_horizon_h: int = 16
    park_foreground_h: int = 128
    park_max_aspect: float = 2.0
    use_pgh: bool = False
    park_routing: bool = False
    park_altitude_bands: int = 3

    # Dynamic Scale Routing & DiAG (RMR-v34)
    use_diag: bool = False
    diag_persp_slope_init: str = "physical"
    use_vertical_gradient_dcap: bool = False
    use_dcap_tilt: bool = True
    dynamic_scale_routing: bool = False
    scale_router_temperature: float = 1.0

    # Trust-region and gating
    trust_region_kappa: float = 0.0
    trust_region_floor: float = 0.005
    foreground_gate: bool = False
    fg_gate_floor: float = 0.70
    adjoint_mode: str = "flat"
    morozov_gamma: float = 0.0
    use_top_down_semantic_gate: bool = False
    tdsg_floor: float = 0.20

    # Dynamic geometry & trust gate
    scale_conditioned_prior: bool = False
    pre_solver_scale_gating: bool = False
    scale_gating_power: float = 1.0
    dynamic_trust_gate: bool = False
    trust_gate_init_bias: float = 1.73

    # Sub-60 Mathematical Operators (Zero-Parameter Measure Enhancements)
    shifted_carrier: bool = False
    shifted_carrier_eps: float = 0.02
    density_adaptive_trust: bool = False
    trust_dense_tau: float = 0.10
    trust_dense_kappa: float = 0.80
    density_scale_gating: bool = False
    density_scale_tau: float = 0.15
    asymmetric_trust: bool = False
    trust_pos_kappa: float = 1.0

    # Scale-Routed Spatial Operators (Gen 12)
    spatial_morozov: bool = False
    morozov_gamma_scales: tuple[float, ...] = (0.25, 0.50, 0.75)
    scale_routed_trust: bool = False
    scale_seeded_carrier: bool = False
    scale_seed_eps: float = 0.02
    trust_region_floor_dense: float = 0.025

    # Curvature warping & BB solver
    density_curvature: bool = False
    use_barzilai_borwein: bool = False
    use_scale_entropy_trust: bool = False
    perspective_scale_bias: bool = False
    perspective_horizon_gate: bool = False
    horizon_cutoff: float = 0.35

    # Decoupled 2D routing & density-gated curvature
    factorized_scale_routing: bool = False
    num_marginal_scales: int = 3
    num_aspect_ratios: int = 2
    gated_density_curvature: bool = False
    curvature_dense_threshold: float = 0.15
    curvature_gate_beta: float = 0.03
    curvature_pool_kernel: int = 8
    curvature_alpha_init: float = -8.0
    density_adaptive_scale: bool = False
    density_scale_gamma: float = 0.0
    density_scale_learnable: bool = False
    scale_prior_boost: float = 0.0
    evidence_anchored_trust: bool = False
    eatr_alpha: float = 0.5

    # Banned solver anti-patterns (retained for validator rejection)
    use_nesterov_momentum: bool = False
    adaptive_relaxation: bool = False
    adaptive_relax_sparse: float = 0.70
    adaptive_relax_dense_boost: float = 0.50
    adaptive_relax_threshold: float = 0.05
    adaptive_relax_scale: float = 0.02
    hybrid_recovery_alpha: float = 0.0
    scale_conditioned_fine_head: bool = False
    density_gated_diffusion: bool = False
    diffusion_dense_threshold: float = 0.15
    diffusion_gate_beta: float = 0.03
    use_perspective_elevation: bool = False
    use_alternating_bb: bool = False

    # BB clamp & cyclic BB (v19/v27 restored baseline)
    bb_clamp_min: float = 0.2
    bb_clamp_max: float = 2.0
    cyclic_bb_length: int = 1

    # RO1 & RO2: Faithful Heteroscedastic Regional Head + Multiscale Morozov
    faithful_dispersion_detach: bool = False
    multiscale_morozov: bool = False
    morozov_scale_beta: float = 1.0
    deficit_carrier_seeding: bool = False
    deficit_seed_eps: float = 0.02
    density_adaptive_morozov: bool = False
    morozov_density_beta: float = 2.0
    dsimr_init_z_s: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.init_m0, str) and self.init_m0.strip().lower() == 'auto':
            self.init_m0 = 0.015763
        elif self.init_m0 is not None:
            self.init_m0 = float(self.init_m0)
        if (self.subpixel_stride2 or self.subpixel_dm) and self.output_stride != 2:
            warnings.warn(
                f"subpixel_stride2/subpixel_dm requires output_stride=2; overriding output_stride={self.output_stride} -> 2.",
                UserWarning, stacklevel=2,
            )
            self.output_stride = 2
        if (self.subpixel_stride2 or self.subpixel_dm or self.output_stride == 2) and self.max_trainable_params == 105000:
            self.max_trainable_params = 200000
        if self.cyclic_bb_length < 1:
            raise ValueError(f"cyclic_bb_length must be >= 1, got {self.cyclic_bb_length}")
        if self.max_trainable_params < 0:
            raise ValueError(f"max_trainable_params must be >= 0, got {self.max_trainable_params}")
        for attr in ('region_sizes_px', 'aspp_dilations', 'hdc_dilations', 'context_dilations', 'morozov_gamma_scales', 'fine_head_dilations'):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, _deep_tuple(getattr(self, attr)))
        for banned in ("use_park", "use_cpcm", "use_perspective_elevation", "use_pgh"):
            if getattr(self, banned, False):
                raise ValueError(f"{banned}=True is permanently BANNED. Use dynamic DiAG instead.")
        if getattr(self, "dynamic_perspective_windows", False):
            raise ValueError("dynamic_perspective_windows=True is permanently BANNED (Anti-Pattern #8). Use use_diag=True instead.")
        if self.use_coord_attn:
            raise ValueError("use_coord_attn=True is permanently BANNED (Anti-Pattern #2). Remove this field.")
        if getattr(self, "use_micro_coord_attn", False):
            raise ValueError("use_micro_coord_attn=True is permanently BANNED (Anti-Pattern #2: Coordinate Attention family).")
        if self.use_nesterov_momentum:
            raise ValueError("use_nesterov_momentum=True is permanently BANNED (Anti-Pattern #5: kinetic overshoot in T=6 solver).")
        if self.use_alternating_bb:
            raise ValueError("use_alternating_bb=True is permanently BANNED (Anti-Pattern #7). Use pure BB-1 with trust damping instead.")
        if self.use_top_down_semantic_gate:
            raise ValueError("use_top_down_semantic_gate=True is permanently BANNED (Anti-Pattern #4: gradient suppression).")
        if self.foreground_gate:
            raise ValueError("foreground_gate=True is permanently BANNED (Anti-Pattern #4: Hard FG-Gate suppression).")
        if self.hybrid_recovery_alpha > 0.0:
            raise ValueError(f"hybrid_recovery_alpha={self.hybrid_recovery_alpha} > 0 is permanently BANNED (Anti-Pattern #6).")
        valid_solvers = ("additive", "multiplicative", "closed_form_rn", "mcbpro", "perspective_mcbpro", "fed_mcbpro", "direct", "peak_concentrated", "pc_solver", "pc_bpro", "dsr_fw", "dsr_fw_solver")
        if self.solver_mode not in valid_solvers:
            raise ValueError(f"Invalid solver_mode '{self.solver_mode}'")
        if self.aspp_gap_mode not in ("add", "gate"):
            raise ValueError(f"aspp_gap_mode must be 'add' or 'gate', got '{self.aspp_gap_mode}'")
        if self.backbone_stride_mode not in ("standard", "split_s8_s16", "dilated_os8", "os8_hdc"):
            raise ValueError(
                f"backbone_stride_mode must be 'standard', 'split_s8_s16', 'dilated_os8', or 'os8_hdc', got '{self.backbone_stride_mode}'"
            )
        if self.pgr_row_stat_mode not in ("mean_max", "mean"):
            raise ValueError(f"pgr_row_stat_mode must be 'mean_max' or 'mean', got '{self.pgr_row_stat_mode}'")
        if self.fine_carrier_type not in ("standard", "mpc"):
            raise ValueError(f"fine_carrier_type must be 'standard' or 'mpc', got '{self.fine_carrier_type}'")
        if self.regional_head_type not in ("probabilistic", "ebgb"):
            raise ValueError(f"regional_head_type must be 'probabilistic' or 'ebgb', got '{self.regional_head_type}'")
        if self.tv_type not in ("laplacian", "charbonnier", "perona_malik"):
            raise ValueError(
                f"tv_type must be 'laplacian', 'charbonnier', or 'perona_malik', got '{self.tv_type}'"
            )
        if self.regional_feature_stats not in ("mean", "mean_std", "sum", "sum_std"):
            raise ValueError(
                f"regional_feature_stats must be 'mean', 'mean_std', 'sum', or 'sum_std', got '{self.regional_feature_stats}'"
            )
        for k in (
            "pm_kappa", "anscombe_tau_dense", "scale_router_temperature",
            "trust_region_floor", "anscombe_c", "adaptive_tau_rho0",
            "shifted_carrier_eps", "trust_dense_tau", "trust_dense_kappa",
            "density_scale_tau", "deficit_seed_eps", "morozov_density_beta", "rn_iterations", "init_m0",
        ):
            _require_positive(k, getattr(self, k))
        for k in (
            "proximal_tau", "floor_tau", "tv_lambda", "trust_region_kappa", "rn_trust_alpha",
            "morozov_gamma", "crest_kappa_0", "crest_eps_seed",
            "morozov_gamma_under", "morozov_rho", "morozov_rho_cap",
        ):
            _require_non_negative(k, getattr(self, k))
        if self.rn_trust_alpha_up is not None and self.rn_trust_alpha_up < 0.0:
            raise ValueError(f"rn_trust_alpha_up must be >= 0.0, got {self.rn_trust_alpha_up}")

        if self.use_cpcm and self.cpcm_hidden <= 0:
            raise ValueError(f"cpcm_hidden must be positive when use_cpcm=True, got {self.cpcm_hidden}")
        if self.proximal_mode not in ("firm", "soft", "none", "clamp"):
            raise ValueError(f"proximal_mode must be 'firm', 'soft', or 'none', got '{self.proximal_mode}'")
        if self.proximal_mu <= 1.0:
            raise ValueError(f"proximal_mu must be > 1.0, got {self.proximal_mu}")
        if self.adjoint_mode not in ("flat", "radon_nikodym", "anscombe_vst"):
            raise ValueError(f"adjoint_mode must be 'flat', 'radon_nikodym', or 'anscombe_vst', got '{self.adjoint_mode}'")
        if self.adjoint_mode == "anscombe_vst":
            self.use_anscombe_sirt = True
        if self.reliability_mode not in ("nb_rate_variance", "rate_variance", "snr", "hybrid_hurdle"):
            raise ValueError(
                f"Unsupported reliability_mode: {self.reliability_mode}. "
                "Must be 'nb_rate_variance', 'snr', or 'hybrid_hurdle'."
            )
        _require_unit_interval("tdsg_floor", self.tdsg_floor)
        _require_unit_interval("fg_gate_floor", self.fg_gate_floor)
        _require_unit_interval("hybrid_recovery_alpha", self.hybrid_recovery_alpha)

    @classmethod
    def from_dict(cls, d: dict | None, **overrides) -> "RMRv3Config":
        """Cleanly instantiate RMRv3Config from dictionary with aliases and type coercion."""
        merged = dict(d or {})
        merged.update(overrides)

        if "backbone" in merged and "backbone_name" not in merged:
            merged["backbone_name"] = merged.pop("backbone")
        if "sirt_omega" in merged and "omega" not in merged:
            merged["omega"] = merged.pop("sirt_omega")

        kwargs: dict = {}
        for f in fields(cls):
            k = f.name
            if k in merged:
                v = merged[k]
                if v is None or (k == "init_m0" and isinstance(v, str) and v.strip().lower() == "auto"):
                    continue
                if "tuple" in str(f.type) and isinstance(v, (list, tuple)):
                    kwargs[k] = tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in v)
                elif f.type in (bool, "bool", int, "int", float, "float", str, "str"):
                    coerce_fn = bool if "bool" in str(f.type) else (int if "int" in str(f.type) else (float if "float" in str(f.type) else str))
                    kwargs[k] = coerce_fn(v)
                else:
                    kwargs[k] = v
        return cls(**kwargs)

def validate_architecture_contract(cfg: RMRv3Config) -> None:
    """Validate architectural invariants and hyperparameter bounds."""
    has_subpixel = cfg.subpixel_stride2 or getattr(cfg, "subpixel_dm", False)
    if cfg.output_stride != 4 and not (has_subpixel and cfg.output_stride == 2):
        raise ValueError(
            "RMR-v3 requires output_stride=4 (or output_stride=2 when subpixel_stride2=True or subpixel_dm=True)"
        )
    if cfg.include_full_image:
        raise ValueError("RMR-v3 registered method requires include_full_image=False")
    if cfg.enable_solver and (cfg.iterations < 1 or cfg.omega <= 0):
        raise ValueError("iterations must be >= 1 and omega > 0 when enable_solver=True")
    if cfg.reliability_mode not in ("nb_rate_variance", "rate_variance", "snr", "hybrid_hurdle"):
        raise ValueError(f"Unsupported reliability_mode: {cfg.reliability_mode}. Must be 'nb_rate_variance', 'snr', or 'hybrid_hurdle'.")
    if len(cfg.region_sizes_px) == 0:
        raise ValueError("region_sizes_px must not be empty")
    if cfg.reliability_weight_min <= 0 or not (cfg.reliability_weight_min < cfg.reliability_weight_max):
        raise ValueError(
            f"reliability_weight_min ({cfg.reliability_weight_min}) must be > 0 and "
            f"< reliability_weight_max ({cfg.reliability_weight_max})"
        )
    if cfg.reliability_rate_std_floor <= 0:
        raise ValueError(f"reliability_rate_std_floor ({cfg.reliability_rate_std_floor}) must be > 0")
    if cfg.head_activation not in ("softplus", "relu", "compact_c1"):
        raise ValueError(f"head_activation must be 'softplus', 'relu', or 'compact_c1', got '{cfg.head_activation}'")

