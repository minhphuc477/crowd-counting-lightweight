from __future__ import annotations

import torch
import torch.nn as nn

from rmr_core.heads import build_fine_head
from rmr_core.necks.blocks import norm_scope
from rmr_core.necks import (
    AdditiveFPNNeck,
    ASPPLiteFPNNeck,
    BiFPNLiteNeck,
    FrankensteinSOTALiteNeck,
    HDCLiteFPNNeck,
    SDFPNNeck,
    HighResPConvFPNNeck,
    LFIS2FPNNeck,
    PAFPNBiNormNeck,
    PAFPNLiteNeck,
    PGRFPNNeck,
    RLKHDCFPNNeck,
    RepASPPLiteNeck,
    RepWeightedFPNNeck,
    SCLFINeck,
    SFILiteFPNNeck,
    VBSRFFPNNeck,
    DecoupledDLKConcatNeck,
)
from rmr_core.scale_routing import ScaleRoutingHead, FactorizedRoutingHead
from rmr_core.operators import RegionSet
from rmr_core.types import RMRModelOutput
from ..regional_head import ProbabilisticRegionalEvidenceHead
from .config import RMRv3Config, _softplus_inverse
from .perspective_geometry import (
    DynamicCameraAnglePredictor,
    DiAGScaleRoutingHead,
    DiAGFactorizedRoutingHead,
)
from .dual_lattice import (
    push_forward_stride2_to_stride4,
    scale_regions_to_stride2,
    SubpixelAllocationHead,
)


def build_neck_module(in_channels: tuple[int, ...], cfg: RMRv3Config) -> nn.Module:
    """Build neck; every block norm follows cfg.norm_type (default 'gn')."""
    with norm_scope(getattr(cfg, "norm_type", "gn")):
        return _build_neck_module(in_channels, cfg)


def _build_neck_module(in_channels: tuple[int, ...], cfg: RMRv3Config) -> nn.Module:
    if cfg.hdc_p4_fusion_mode != "add" and cfg.neck_type != "hdc_lite":
        raise ValueError("Non-additive hdc_p4_fusion_mode requires neck_type='hdc_lite'.")
    if cfg.neck_type == "rep_weighted":
        return RepWeightedFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            context_dilations=cfg.context_dilations,
        )
    if cfg.neck_type == "aspp_lite":
        return ASPPLiteFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            aspp_dilations=cfg.aspp_dilations,
            use_aspp_gap=cfg.use_aspp_gap,
            aspp_gap_mode=getattr(cfg, "aspp_gap_mode", "add"),
        )
    if cfg.neck_type == "sd_fpn":
        return SDFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            hdc_dilations=cfg.hdc_dilations,
            use_hdc_context=bool(getattr(cfg, "csf_use_hdc", True)),
            use_sd_fuse=bool(getattr(cfg, "use_sd_fuse", True)),
            sd_fuse_reduction=int(getattr(cfg, "sd_fuse_reduction", 4)),
        )
    if cfg.neck_type == "hdc_lite":
        return HDCLiteFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            hdc_dilations=cfg.hdc_dilations,
            use_gap=cfg.use_aspp_gap,
            aspp_gap_mode=getattr(cfg, "aspp_gap_mode", "add"),
            p4_fusion_mode=cfg.hdc_p4_fusion_mode,
            ref4_no_gn2=bool(getattr(cfg, "ref4_no_gn2", False)),
        )
    if cfg.neck_type == "sfi_lite":
        return SFILiteFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            hdc_dilations=cfg.hdc_dilations,
            use_gap=cfg.use_aspp_gap,
            aspp_gap_mode=getattr(cfg, "aspp_gap_mode", "gate"),
            norm_free_hf=bool(getattr(cfg, "sfi_norm_free_hf", False)),
            use_hdc_proj=bool(getattr(cfg, "sfi_use_hdc_proj", False)),
            hdc_proj_groups=int(getattr(cfg, "sfi_hdc_proj_groups", 2)),
            use_laplacian=bool(getattr(cfg, "sfi_use_laplacian", True)),
            use_selective_gate=bool(getattr(cfg, "sfi_use_selective_gate", True)),
            use_hdc=bool(getattr(cfg, "sfi_use_hdc", True)),
            decomp_mode=str(getattr(cfg, "sfi_decomp_mode", "laplacian")),
            gate_mode=str(getattr(cfg, "sfi_gate_mode", "selective")),
            hf_norm_mode=str(getattr(cfg, "sfi_hf_norm_mode", "none")),
            hf_gate_mode=str(getattr(cfg, "sfi_hf_gate_mode", "coupled")),
            hf_act_mode=str(getattr(cfg, "sfi_hf_act_mode", "tanh")),
            pad_aware_laplacian=bool(getattr(cfg, "sfi_pad_aware_laplacian", False)),
        )
    if cfg.neck_type == "lfi_s2":
        return LFIS2FPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            s2_width=int(getattr(cfg, "lfi_s2_width", 16)),
            hdc_dilations=cfg.hdc_dilations,
            use_hdc_proj=bool(getattr(cfg, "sfi_use_hdc_proj", True)),
            hdc_proj_groups=int(getattr(cfg, "sfi_hdc_proj_groups", 2)),
            hf_act_mode=str(getattr(cfg, "sfi_hf_act_mode", "linear")),
            pad_aware_laplacian=bool(getattr(cfg, "sfi_pad_aware_laplacian", True)),
        )
    if cfg.neck_type == "frankenstein_lite":
        return FrankensteinSOTALiteNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
        )
    if cfg.neck_type == "rlk_hdc":
        return RLKHDCFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            hdc_dilations=cfg.hdc_dilations,
            use_gap=cfg.use_aspp_gap,
            use_fast_norm_fusion=getattr(cfg, "use_fast_norm_fusion", True),
            aspp_gap_mode=getattr(cfg, "aspp_gap_mode", "add"),
        )
    if cfg.neck_type == "rep_aspp_lite":
        return RepASPPLiteNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            aspp_dilations=cfg.aspp_dilations,
            use_aspp_gap=cfg.use_aspp_gap,
            aspp_gap_mode=getattr(cfg, "aspp_gap_mode", "add"),
        )
    if cfg.neck_type == "bifpn_lite":
        return BiFPNLiteNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            use_gap=cfg.use_aspp_gap,
        )
    if cfg.neck_type == "pafpn_binorm":
        return PAFPNBiNormNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
        )
    if cfg.neck_type == "pafpn_lite":
        return PAFPNLiteNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
        )
    if cfg.neck_type == "pgr_fpn":
        return PGRFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            row_stat_mode=str(getattr(cfg, "pgr_row_stat_mode", "mean_max")),
        )
    if cfg.neck_type == "sc_lfi":
        return SCLFINeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            decomp_mode=str(getattr(cfg, "sfi_decomp_mode", "laplacian")),
            pad_aware_laplacian=bool(getattr(cfg, "sfi_pad_aware_laplacian", True)),
            hf_act_mode=str(getattr(cfg, "sfi_hf_act_mode", "linear")),
        )
    if cfg.neck_type == "pconv_fpn":
        return HighResPConvFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
        )
    if cfg.neck_type == "dlk_concat_fpn":
        return DecoupledDLKConcatNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
        )
    if cfg.neck_type in ("vb_fpn", "vb_rf_fpn", "srf_fpn"):
        return VBSRFFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            use_balanced_fusion=(cfg.neck_type != "srf_fpn"),
            use_spatial_rf_select=(cfg.neck_type != "vb_fpn"),
            hdc_dilations=tuple(getattr(cfg, "hdc_dilations", (1, 2, 3))),
        )
    if cfg.neck_type == "additive":
        return AdditiveFPNNeck(
            in_channels=in_channels,
            width=cfg.feature_width,
            context_dilations=getattr(cfg, "context_dilations", (1, 2, 3)),
            ref4_no_gn2=bool(getattr(cfg, "ref4_no_gn2", False)),
        )
    raise ValueError(
        f"Unsupported neck_type: '{cfg.neck_type}'. "
        "Must be 'additive', 'aspp_lite', 'hdc_lite', 'sfi_lite', 'rlk_hdc', 'rep_weighted', "
        "'rep_aspp_lite', 'bifpn_lite', 'pafpn_binorm', or 'pconv_fpn'."
    )


def build_scale_router(
    cfg: RMRv3Config,
) -> tuple[DynamicCameraAnglePredictor | None, nn.Module | None]:
    """Build dynamic scale routing and perspective head."""
    if cfg.use_diag:
        dcap = DynamicCameraAnglePredictor(
            cfg.feature_width,
            len(cfg.region_sizes_px),
            use_vertical_gradient=getattr(cfg, "use_vertical_gradient_dcap", False),
        )
        use_tilt = getattr(cfg, "use_dcap_tilt", True)
        if cfg.factorized_scale_routing:
            router: nn.Module | None = DiAGFactorizedRoutingHead(
                cfg.feature_width,
                cfg.num_marginal_scales,
                cfg.num_aspect_ratios,
                cfg.scale_router_temperature,
                use_tilt=use_tilt,
            )
        elif cfg.use_diag:
            router = DiAGScaleRoutingHead(
                cfg.feature_width,
                len(cfg.region_sizes_px),
                cfg.scale_router_temperature,
                use_tilt=use_tilt,
            )
        elif cfg.dynamic_scale_routing:
            router = ScaleRoutingHead(
                cfg.feature_width, len(cfg.region_sizes_px), cfg.scale_router_temperature
            )
        else:
            router = None
        return dcap, router

    if cfg.factorized_scale_routing:
        return None, FactorizedRoutingHead(
            cfg.feature_width, cfg.num_marginal_scales, cfg.num_aspect_ratios, cfg.scale_router_temperature
        )
    if cfg.dynamic_scale_routing:
        return None, ScaleRoutingHead(
            cfg.feature_width, len(cfg.region_sizes_px), cfg.scale_router_temperature
        )
    return None, None


def build_1x1_gate(enabled: bool, in_channels: int) -> nn.Conv2d | None:
    """Instantiate a calibrated 1x1 foreground/semantic gating convolution."""
    if not enabled:
        return None
    gate = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)
    nn.init.normal_(gate.weight, std=0.01)
    nn.init.constant_(gate.bias, 2.0)
    return gate


def build_fine_carrier_head(cfg: RMRv3Config, c2_channels: int = 0) -> nn.Module:
    """Construct fine head; trunk norms follow cfg.norm_type (default 'gn')."""
    with norm_scope(getattr(cfg, "norm_type", "gn")):
        return _build_fine_carrier_head(cfg, c2_channels)


def _build_fine_carrier_head(cfg: RMRv3Config, c2_channels: int = 0) -> nn.Module:
    init_bias = _softplus_inverse(cfg.init_m0)
    if getattr(cfg, "head_type", "standard") == "hsi":
        from rmr_core.hsi_head import HSIHead
        return HSIHead(
            width=cfg.feature_width,
            center_subpixel=bool(getattr(cfg, "hsi_center_subpixel", True)),
        )
    if getattr(cfg, "head_type", "standard") == "csf_mr_subpixel":
        from rmr_core.csf_mr_head import CSFMRSubpixelHead
        return CSFMRSubpixelHead(
            width=cfg.feature_width,
            init_bias=float(init_bias),
            temp_softplus=cfg.temp_softplus,
            floor_tau=cfg.floor_tau,
            density_adaptive_scale=getattr(cfg, "density_adaptive_scale", False),
            density_scale_gamma=getattr(cfg, "density_scale_gamma", 0.0),
            density_scale_learnable=getattr(cfg, "density_scale_learnable", False),
            head_activation=getattr(cfg, "head_activation", "softplus"),
            head_blocks=getattr(cfg, "head_blocks", 1),
            subpixel_kernel_size=getattr(cfg, "subpixel_kernel_size", 3),
            dsimr_init_z_s=float(getattr(cfg, "dsimr_init_z_s", 0.0)),
            block_stride=int(getattr(cfg, "csf_block_stride", 16)),
            use_hdc=bool(getattr(cfg, "csf_use_hdc", True)),
            hdc_dilations=tuple(getattr(cfg, "hdc_dilations", (1, 2, 3))),
        )
    if getattr(cfg, "fine_carrier_type", "standard") == "mpc":
        from rmr_core.mpc_head import MicroSpatialPolyphaseCarrierHead
        return MicroSpatialPolyphaseCarrierHead(
            width=cfg.feature_width,
            init_bias=float(init_bias),
            subpixel_stride2=cfg.subpixel_stride2,
            floor_tau=cfg.floor_tau,
            head_blocks=getattr(cfg, "head_blocks", 1),
        )
    head_width = (
        int(getattr(cfg, "lfi_s2_width", 16))
        if (cfg.neck_type == "lfi_s2" and getattr(cfg, "head_type", "standard") == "native_s2_dsimr")
        else cfg.feature_width
    )
    return build_fine_head(
        width=head_width,
        scale_conditioned_fine_head=cfg.scale_conditioned_fine_head,
        num_scales=len(cfg.region_sizes_px),
        init_bias=init_bias,
        temp_softplus=cfg.temp_softplus,
        scale_conditioned_prior=cfg.scale_conditioned_prior,
        density_curvature=cfg.density_curvature,
        gated_density_curvature=cfg.gated_density_curvature,
        curvature_dense_threshold=cfg.curvature_dense_threshold,
        curvature_gate_beta=cfg.curvature_gate_beta,
        curvature_pool_kernel=cfg.curvature_pool_kernel,
        subpixel_stride2=cfg.subpixel_stride2,
        floor_tau=cfg.floor_tau,
        curvature_alpha_init=getattr(cfg, "curvature_alpha_init", -8.0),
        density_adaptive_scale=getattr(cfg, "density_adaptive_scale", False),
        density_scale_gamma=getattr(cfg, "density_scale_gamma", 0.0),
        density_scale_learnable=getattr(cfg, "density_scale_learnable", False),
        scale_prior_boost=getattr(cfg, "scale_prior_boost", 0.0),
        head_activation=getattr(cfg, "head_activation", "softplus"),
        head_blocks=getattr(cfg, "head_blocks", 1),
        head_type=getattr(cfg, "head_type", "standard"),
        fine_head_dilations=getattr(cfg, "fine_head_dilations", (1, 2)),
        subpixel_kernel_size=getattr(cfg, "subpixel_kernel_size", 3),
        dsimr_init_z_s=float(getattr(cfg, "dsimr_init_z_s", 2.0)),
        c2_channels=int(c2_channels),
        ler_use_persp_prior=bool(getattr(cfg, "ler_use_persp_prior", False)),
        use_film=bool(
            getattr(cfg, "fine_head_use_film", True)
            and (
                getattr(cfg, "use_diag", False)
                or getattr(cfg, "factorized_scale_routing", False)
                or getattr(cfg, "dynamic_scale_routing", False)
            )
        ),
    )


def build_regional_evidence_head(cfg: RMRv3Config) -> nn.Module:
    """Construct probabilistic regional evidence head from configuration."""
    if getattr(cfg, "regional_head_type", "probabilistic") == "ebgb":
        from rmr_v3.ebgb_head import UnsaturableRegionalEvidenceHead
        return UnsaturableRegionalEvidenceHead(
            region_sizes_px=cfg.region_sizes_px,
            feature_dim=cfg.feature_width,
            hidden_dim=cfg.region_head_hidden,
            regional_feature_stats=cfg.regional_feature_stats,
            native_scale_pooling=cfg.native_scale_pooling,
            dispersion_min=cfg.dispersion_min,
            dispersion_max=cfg.dispersion_max,
            hurdle_head=getattr(cfg, "hurdle_head", True),
        )
    return ProbabilisticRegionalEvidenceHead(
        feature_dim=cfg.feature_width,
        hidden=cfg.region_head_hidden,
        init_rate=cfg.init_m0,
        region_sizes_px=cfg.region_sizes_px,
        dispersion_init=cfg.dispersion_init,
        dispersion_min=cfg.dispersion_min,
        dispersion_max=cfg.dispersion_max,
        native_scale_pooling=cfg.native_scale_pooling,
        regional_feature_stats=cfg.regional_feature_stats,
        hurdle_head=cfg.hurdle_head,
        floor_tau=cfg.floor_tau,
        faithful_dispersion_detach=getattr(cfg, "faithful_dispersion_detach", False),
    )


def package_subpixel_output(
    out: RMRModelOutput,
    p4: torch.Tensor,
    allocator: SubpixelAllocationHead | None,
    subpixel_stride2: bool,
    h_in: int,
    w_in: int,
    regions_solver: RegionSet,
    regions_carrier: RegionSet | None = None,
) -> None:
    """Reconcile subpixel dual-lattice outputs and mass conservation."""
    if subpixel_stride2:
        out["y_carrier"] = push_forward_stride2_to_stride4(out.y)
        out["y0_carrier"] = push_forward_stride2_to_stride4(out.y0)
        out["regions_carrier"] = regions_carrier if regions_carrier is not None else regions_solver
    elif allocator is not None:
        target_h2, target_w2 = (h_in + 1) // 2, (w_in + 1) // 2
        out["y_carrier"] = out.y
        out["y0_carrier"] = out.y0
        out["regions_carrier"] = regions_solver
        y2_raw, y02_raw = allocator.forward_pair(p4, out.y, out.y0)
        y2_alloc = y2_raw[..., :target_h2, :target_w2]
        y02_alloc = y02_raw[..., :target_h2, :target_w2]
        m4_y = out.y.sum(dim=(-2, -1), keepdim=True)
        m2_y = y2_alloc.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        out["y"] = y2_alloc * (m4_y / m2_y)
        m4_y0 = out.y0.sum(dim=(-2, -1), keepdim=True)
        m2_y0 = y02_alloc.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        out["y0"] = y02_alloc * (m4_y0 / m2_y0)
        out["regions"] = scale_regions_to_stride2(regions_solver, target_h2, target_w2)
    else:
        out["y_carrier"] = out.y
        out["y0_carrier"] = out.y0
