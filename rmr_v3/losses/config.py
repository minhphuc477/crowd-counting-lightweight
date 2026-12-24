from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class RMRv3LossConfig:
    # Primary loss weights
    lambda_count: float = 1.0
    lambda_count_l1: float = 0.0
    lambda_flat_dm16: float = 1.0
    lambda_bayesian: float = 0.025
    lambda_cell: float = 0.50
    lambda_region_nb: float = 0.20
    lambda_region_count: float = 0.0
    lambda_hurdle: float = 0.10
    lambda_trunc_nb: float = 0.20
    lambda_fidt: float = 1.0
    lambda_ot: float = 1.0
    lambda_rn_transport: float = 0.0

    # Loss mode selection
    allocation_loss_type: str = "flat_dm16"  # "flat_dm16" | "bayesian" | "ot_sinkhorn" | "fidt" | "dual_bayesian_dm16" | "radon_ot" | "dual_bayesian_radon_ot" | "sn_voronoi_poisson"
    lambda_sn_vp: float = 1.0
    sn_vp_lambda_center: float = 0.1
    sn_vp_lambda_global: float = 0.5
    sn_vp_chunk_size: int = 4096
    sn_vp_norm_mode: str = "canonical"  # 'canonical' | 'sqrt' | 'count'
    sn_vp_norm_ref: float = 100.0
    bayesian_sigma: float = 8.0
    bayesian_background_ratio: float = 0.10
    bayesian_norm_mode: str = "canonical"  # "canonical" | "count" | "square_root"
    bayesian_canonical_bg: bool = True
    bayesian_adaptive_sigma: bool = False
    bayesian_sigma_min: float = 2.0
    bayesian_sigma_max: float = 16.0
    ot_reg: float = 10.0
    ot_num_iters: int = 20
    fidt_k: float = 6.0
    fidt_loss_type: str = "smooth_l1"
    fidt_normalize_by_count: bool = True
    lambda_radon_ot: float = 1.0
    radon_ot_projections: int = 4
    radon_ot_norm_ref: float = 100.0
    radon_ot_scale_by_length: bool = False
    empty_scene_full_weight: bool = False

    # Count loss configuration
    count_loss_mode: str = "nb"  # "nb" | "log1p" | "l1"
    count_nb_dispersion: float = 50.0
    count_target: str = "default"  # "default" (uses dm_target) | "y" | "y0" | "dual"

    # Allocation loss configuration
    output_stride: int = 4
    dm_block_px: int = 16
    auto_scale_kappa: bool = True
    kappa_flat16: float = 20.0
    normalize_flat_dm16: bool = True
    dm_norm_mode: str = "count"  # "count" (legacy O(1/N^2)) | "head_balanced" (scale-invariant O(1)) | "none" (O(1/N))
    dm_ref_count: float = 100.0
    dm_strict: bool = False
    dm_target: str = "y"  # "y" | "y0" | "dual"
    cell_target: str = "default"  # "default" (uses dm_target) | "y" | "y0" | "dual"

    # Multi-scale / Hierarchical DM loss
    use_multiscale_dm: bool = False
    use_hierarchical_dm: bool = False
    dm_block_sizes_px: tuple[int, ...] = (16, 32, 64)
    dm_weights: tuple[float, ...] = (1.0, 0.5, 0.25)
    dm_kappas: tuple[float, ...] = (20.0, 20.0, 20.0)

    # Cell loss configuration
    cell_loss_mode: str = "balanced"  # "balanced" | "mass_weighted" | "count_invariant" | "ci_cell"
    cell_beta: float = 1.0
    cell_mass_weight_eps: float = 1e-3
    cell_mass_weight_alpha: float = 1.0  # relative crowd boost
    cell_mass_weight_gamma: float = 1.0  # exponent on normalized crowd mass distribution
    # DEPRECATED: cell_tau_head was used in CI-Cell v1 (broken). Ignored in v2.
    cell_tau_head: float = 0.08
    cell_alpha: float = 2.0             # foreground boost multiplier for CI-Cell v2
    cell_fg_ratio: float = 0.67         # foreground loss weight in count_harmonized cell loss (0 to 1)
    cell_norm_power: float = 1.0        # power exponent for positive mass norm (1.0 = std, 0.5 = sqrt)
    cell_power: float | None = None      # alias for cell_norm_power
    cell_norm_ref: float = 100.0        # reference count for balanced normalization anchor
    cell_gaussian_sigma: float = 2.0    # Gaussian sigma for continuous density map ground truth when cell_loss_mode is 'mse' or 'l1'

    lambda_curvature: float = 0.0        # weight for curvature power loss (0 = disabled)
    lambda_hard_bg: float = 0.0          # weight for top-k hard background loss (0 = disabled)
    hard_bg_ratio: float = 0.10          # fraction of worst false alarm background pixels to penalize
    lambda_fg_gate: float = 0.0          # weight for foreground gate BCE loss (0 = disabled)
    lambda_support_bce: float = 0.0      # weight for DSIMR support gate z_s BCE loss (0 = disabled)
    lambda_pos_intensity: float = 0.0    # weight for DSIMR Stride-4 positive-cell intensity anchoring (0 = disabled)
    support_bce_kernel: int = 5          # dilation kernel on Stride-4 binary point support mask
    support_bce_pos_weight: float = 2.0  # positive recall weight for DSIMR support gate BCE
    lambda_sd_sup: float = 0.0           # legacy combined weight (unused when sup4/sup16 set)
    lambda_sd_sup4: float = 0.0          # Ternary Ignore-Halo support BCE on z_s (0.0 in Round-1 Clean)
    lambda_sd_sup16: float = 0.0         # ToCA support focal BCE on P16
    lambda_sd_aux: float = 0.0           # weight for SD-Count stride-16 Anscombe aux loss
    sd_sup_pos_weight: float = 2.0
    sd_sup_focal_gamma: float = 1.5
    sd_ignore_halo_kernel: int = 5
    # Scale equivariance / invariance aux loss ("none" | "slice_si" | "aspf")
    scale_equiv_mode: str = "none"
    lambda_slice_si: float = 0.50
    lambda_aspf_spatial: float = 0.50
    lambda_aspf_cnt_cons: float = 0.25
    lambda_aspf_aux_gt: float = 0.25
    scale_equiv_warmup_epochs: int = 15
    scale_equiv_rampup_epochs: int = 30
    lambda_strauss: float = 0.0          # weight for Strauss hard-core repulsion regularizer (0 = disabled)
    strauss_radius: int = 1              # exclusion radius in cells for Strauss repulsion

    # Dual-Lattice Carrier Supervision (RMR-v30 H2/H3: subpixel_stride2=True)
    lambda_carrier_cell: float = 0.0    # carrier (Stride 4) mass-weighted cell loss weight
    lambda_fine_cell: float = 0.0       # fine (Stride 2) mass-weighted cell loss weight

    # RMR-v12 Density-Gated Curvature additions
    curvature_gate_threshold: float = 0.0  # density threshold to activate curvature loss (0 = disabled / full image)
    curvature_gate_kernel: int = 5         # kernel size for local density pooling (covers 20x20 px at stride 4)
    curvature_gate_mode: str = "none"      # "none" | "hard" | "soft"
    curvature_gate_scale: float = 0.02     # temperature for soft sigmoid transition

    # RMR-v13 Physical Scale Alignment Loss additions
    lambda_scale_align: float = 0.0      # weight for physical scale alignment loss (0 = disabled)
    scale_align_tau_dense: float = 0.12  # local density threshold for fine scale (16x16)
    scale_align_tau_sparse: float = 0.03 # local density threshold for coarse scale (64x64)
    scale_align_kernel: int = 5          # kernel size for local density estimation
    scale_align_mask_bg: bool = True     # RMR-v14: mask out background pixels from scale alignment KL loss

    # RMR-v20 High-Density Sample-Level Loss Scaling (0 params)
    density_loss_scaling: bool = False
    dense_loss_thresh: float = 100.0
    dense_loss_norm: float = 150.0
    dense_loss_alpha: float = 1.0
    dense_loss_max_boost: float = 2.0

    # RMR-v21 Elementwise Sample-Level Loss Scaling (0 params)
    elementwise_dense_scaling: bool = False

    # Spectral Loss configuration (Hypothesis H2/H8)
    use_spectral_loss: bool = False
    lambda_spectral: float = 0.0
    spectral_beta: float = 2.0
    lambda_spectral_dc: float = 1.0
    spectral_omega_0: float = 0.05
    spectral_bandpass: bool = False
    spectral_omega_low: float = 0.02
    spectral_omega_high: float = 0.35
    spectral_transform: str = "fft"

    # Characteristic Function Loss (ChfL - Shu et al. CVPR 2022)
    use_chfl_loss: bool = False
    lambda_chfl: float = 0.0
    chfl_num_frequencies: int = 64
    chfl_omega_max: float = 0.5
    chfl_canonical: bool = True
    chfl_step: int = 16
    chfl_tik: float = 0.01
    chfl_bandwidth: float = 8.0

    # Mass-Weighted & Faithful Beta-NB Regional Loss (RO1: Seitzer et al. ICLR 2022; Stirn et al. AISTATS 2023)
    regional_mass_weight_alpha: float = 0.0
    regional_nb_beta: float = 0.0
    faithful_regional_nb: bool = False
    normalize_beta_weights: bool = False

    def __post_init__(self) -> None:
        if self.cell_power is not None:
            self.cell_norm_power = float(self.cell_power)
        if self.spectral_transform not in ("fft", "dct"):
            raise ValueError(f"spectral_transform must be 'fft' or 'dct', got '{self.spectral_transform}'")
        if self.regional_mass_weight_alpha < 0.0:
            raise ValueError(f"regional_mass_weight_alpha must be non-negative, got {self.regional_mass_weight_alpha}")
        if not (0.0 <= self.regional_nb_beta <= 1.0):
            raise ValueError(f"regional_nb_beta must be in [0.0, 1.0], got {self.regional_nb_beta}")
        if self.lambda_spectral < 0.0:
            raise ValueError(f"lambda_spectral must be non-negative, got {self.lambda_spectral}")
        if self.lambda_spectral_dc < 0.0:
            raise ValueError(f"lambda_spectral_dc must be non-negative, got {self.lambda_spectral_dc}")
        if self.spectral_beta <= 0.0:
            raise ValueError(f"spectral_beta must be strictly positive, got {self.spectral_beta}")
        if self.use_hierarchical_dm and not self.use_multiscale_dm:
            self.use_multiscale_dm = True
        if self.dm_target not in ("y", "y0", "dual"):
            raise ValueError(f"dm_target must be 'y', 'y0', or 'dual', got '{self.dm_target}'")
        if self.count_loss_mode not in ("nb", "log1p", "l1", "smooth_l1", "huber", "anscombe"):
            raise ValueError(
                f"count_loss_mode must be 'nb', 'log1p', 'l1', 'smooth_l1', or 'anscombe', "
                f"got '{self.count_loss_mode}'"
            )
        if self.cell_loss_mode not in ("balanced", "mass_weighted", "count_invariant", "ci_cell", "count_harmonized", "mse", "l1"):
            raise ValueError(
                f"cell_loss_mode must be 'balanced', 'mass_weighted', 'count_invariant', "
                f"'count_harmonized', 'mse', or 'l1', got '{self.cell_loss_mode}'"
            )
        if self.cell_tau_head <= 0.0:
            raise ValueError(f"cell_tau_head must be strictly positive, got {self.cell_tau_head}")
        if self.cell_alpha < 0.0:
            raise ValueError(f"cell_alpha must be non-negative, got {self.cell_alpha}")
        if self.allocation_loss_type not in (
            "flat_dm16", "bayesian", "ot_sinkhorn", "fidt",
            "dual_bayesian_dm16", "radon_ot", "dual_bayesian_radon_ot",
            "sn_voronoi_poisson", "none",
        ):
            raise ValueError(
                f"allocation_loss_type must be 'flat_dm16', 'bayesian', 'ot_sinkhorn', 'fidt', "
                f"'dual_bayesian_dm16', 'radon_ot', 'dual_bayesian_radon_ot', 'sn_voronoi_poisson', or 'none', got '{self.allocation_loss_type}'"
            )
        if self.fidt_k <= 0.0:
            raise ValueError(f"fidt_k must be strictly positive, got {self.fidt_k}")
        if self.lambda_chfl < 0.0:
            raise ValueError(f"lambda_chfl must be non-negative, got {self.lambda_chfl}")
        if self.chfl_omega_max <= 0.0:
            raise ValueError(f"chfl_omega_max must be strictly positive, got {self.chfl_omega_max}")
        if self.cell_mass_weight_gamma <= 0.0:
            raise ValueError(f"cell_mass_weight_gamma must be strictly positive, got {self.cell_mass_weight_gamma}")
        if not (0.0 <= self.cell_fg_ratio <= 1.0):
            raise ValueError(f"cell_fg_ratio must be in [0.0, 1.0], got {self.cell_fg_ratio}")
        if self.curvature_gate_mode not in ("none", "hard", "soft"):
            raise ValueError(f"curvature_gate_mode must be 'none', 'hard', or 'soft', got '{self.curvature_gate_mode}'")
        if self.lambda_count_l1 < 0.0:
            raise ValueError(f"lambda_count_l1 must be non-negative, got {self.lambda_count_l1}")
        if self.lambda_curvature < 0.0:
            raise ValueError(f"lambda_curvature must be non-negative, got {self.lambda_curvature}")
        if self.lambda_hard_bg < 0.0:
            raise ValueError(f"lambda_hard_bg must be non-negative, got {self.lambda_hard_bg}")
        if not (0.0 < self.hard_bg_ratio <= 1.0):
            raise ValueError(f"hard_bg_ratio must be in (0.0, 1.0], got {self.hard_bg_ratio}")
        if self.lambda_fg_gate < 0.0:
            raise ValueError(f"lambda_fg_gate must be non-negative, got {self.lambda_fg_gate}")
        if self.lambda_support_bce < 0.0:
            raise ValueError(f"lambda_support_bce must be non-negative, got {self.lambda_support_bce}")
        if self.lambda_pos_intensity < 0.0:
            raise ValueError(f"lambda_pos_intensity must be non-negative, got {self.lambda_pos_intensity}")
        if self.support_bce_kernel <= 0 or self.support_bce_kernel % 2 == 0:
            raise ValueError(f"support_bce_kernel must be a positive odd integer, got {self.support_bce_kernel}")
        if self.support_bce_pos_weight <= 0.0:
            raise ValueError(f"support_bce_pos_weight must be strictly positive, got {self.support_bce_pos_weight}")
        if self.lambda_scale_align < 0.0:
            raise ValueError(f"lambda_scale_align must be non-negative, got {self.lambda_scale_align}")
        if self.lambda_rn_transport < 0.0:
            raise ValueError(f"lambda_rn_transport must be non-negative, got {self.lambda_rn_transport}")
        if self.lambda_carrier_cell < 0.0:
            raise ValueError(f"lambda_carrier_cell must be non-negative, got {self.lambda_carrier_cell}")
        if self.lambda_fine_cell < 0.0:
            raise ValueError(f"lambda_fine_cell must be non-negative, got {self.lambda_fine_cell}")
        if self.scale_align_tau_dense <= self.scale_align_tau_sparse:
            raise ValueError(
                f"scale_align_tau_dense ({self.scale_align_tau_dense}) must be > "
                f"scale_align_tau_sparse ({self.scale_align_tau_sparse})"
            )

        if self.scale_align_kernel <= 0 or self.scale_align_kernel % 2 == 0:
            raise ValueError(
                f"scale_align_kernel must be a positive odd integer, got {self.scale_align_kernel}"
            )


    @classmethod
    def from_dict(cls, d: dict | None) -> "RMRv3LossConfig":
        if not d:
            return cls()

        field_map = {f.name: f for f in dataclasses.fields(cls)}
        kwargs: dict = {}
        use_multi = bool(d.get("use_multiscale_dm", d.get("use_hierarchical_dm", False)))
        kwargs["use_multiscale_dm"] = use_multi
        kwargs["use_hierarchical_dm"] = use_multi

        for k, v in d.items():
            if k in ("use_multiscale_dm", "use_hierarchical_dm"):
                continue
            if k not in field_map or k.startswith("_"):
                continue
            field = field_map[k]
            default_val = (
                field.default
                if field.default is not dataclasses.MISSING
                else (field.default_factory() if field.default_factory is not dataclasses.MISSING else None)
            )
            if isinstance(default_val, bool):
                kwargs[k] = bool(v)
            elif isinstance(default_val, int):
                kwargs[k] = int(v)
            elif isinstance(default_val, float):
                kwargs[k] = float(v)
            elif isinstance(default_val, str):
                kwargs[k] = str(v)
            elif isinstance(default_val, tuple) and isinstance(v, (list, tuple)):
                kwargs[k] = tuple(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)
