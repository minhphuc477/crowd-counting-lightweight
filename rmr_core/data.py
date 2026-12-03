from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

# Prevent crashes on truncated images in wild crowd counting datasets
ImageFile.LOAD_TRUNCATED_IMAGES = True

from .manifests import compute_manifest_density, resolve_image_path, resolve_manifest_path
from .reproducibility import trim_host_memory
from .transforms import (
    cap_image_resolution,
    normalize_image,
    rasterize_points,
    resolve_backbone_norm_mode,
    train_transform,
)


class CrowdManifestDataset(Dataset):
    """Standardized Crowd Counting Dataset with Zero-Stall In-Memory RAM Caching."""

    resolve_norm = staticmethod(resolve_backbone_norm_mode)

    def __init__(
        self,
        manifest: str | Path,
        train: bool,
        output_stride: int = 4,
        crop_size: int = 512,
        scale_range: tuple[float, float] = (0.75, 1.25),
        hflip_prob: float = 0.5,
        brightness_jitter: float = 0.0,
        contrast_jitter: float = 0.0,
        gamma_jitter: tuple[float, float] = (1.0, 1.0),
        random_invert_prob: float = 0.0,
        pad_small_images: bool = False,
        boundary_margin: float = 0.0,
        max_size: int = 2048,
        saturation_jitter: float = 0.0,
        grayscale_prob: float = 0.0,
        random_erasing_prob: float = 0.0,
        erasing_scale: tuple[float, float] = (0.005, 0.03),
        erasing_ratio: tuple[float, float] = (0.5, 2.0),
        erasing_max_patches: int = 2,
        erasing_drop_points: bool = False,
        data_root: str | Path | None = None,
        cache_images: bool = True,
        preload: bool = False,
        crowd_aware_crop: bool = True,
        crowd_aware_prob: float = 0.50,
        stratified_crowd_crop: bool = False,
        norm_mode: str = "inception",
    ):
        manifest_path = Path(manifest)
        if manifest_path.name in ("sha_a_train.jsonl", "sha_a_val.jsonl"):
            raise ValueError(
                f"Forbidden legacy split '{manifest}' under Zero Ad-hoc Split Policy. "
                "Use canonical benchmarks."
            )

        resolved_manifest = resolve_manifest_path(manifest, data_root=data_root)
        self.manifest = resolved_manifest if resolved_manifest is not None else Path(manifest)
        if not self.manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest} (requested '{manifest}')")
        self.root = Path(data_root) if data_root is not None else self.manifest.parent
        self.train = train
        self.output_stride = int(output_stride)
        self.crop_size = int(crop_size)
        self.scale_range = tuple(scale_range)
        self.hflip_prob = float(hflip_prob)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.gamma_jitter = (float(gamma_jitter[0]), float(gamma_jitter[1]))
        self.random_invert_prob = float(random_invert_prob)
        self.pad_small_images = bool(pad_small_images)
        self.boundary_margin = float(boundary_margin)
        self.max_size = int(max_size)
        self.saturation_jitter = float(saturation_jitter)
        self.grayscale_prob = float(grayscale_prob)
        self.random_erasing_prob = float(random_erasing_prob)
        self.erasing_scale = (float(erasing_scale[0]), float(erasing_scale[1]))
        self.erasing_ratio = (float(erasing_ratio[0]), float(erasing_ratio[1]))
        self.erasing_max_patches = int(erasing_max_patches)
        self.erasing_drop_points = bool(erasing_drop_points)
        self.cache_images = bool(cache_images)
        self.crowd_aware_crop = bool(crowd_aware_crop)
        self.crowd_aware_prob = float(crowd_aware_prob)
        self.stratified_crowd_crop = bool(stratified_crowd_crop)
        self.norm_mode = resolve_backbone_norm_mode(None, norm_mode)
        self._raw_bytes_cache: dict[int, bytes] = {}
        self._raw_bytes_total: int = 0
        self._max_cache_bytes: int = 256 * 1024 * 1024  # 256 MB cap prevents RSS bloat
        self._getitem_calls: int = 0
        with self.manifest.open("r", encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]

        # Safeguard: Prevent multi-worker RAM explosion on large datasets (> 500 images, e.g. QNRF, NWPU)
        if self.cache_images and len(self.items) > 500 and not preload:
            self.cache_images = False
        # Shared disk cache for pre-capped images (> max_size) across all DataLoader workers
        self._cap_cache_dir: Path | None = (
            (self.root / f".cap_cache_{self.max_size}") if (not self.cache_images and self.max_size > 0) else None
        )

        seen_ids, seen_images = set(), set()
        for idx, it in enumerate(self.items):
            sid = str(it.get("id", idx))
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample ID '{sid}' in manifest '{self.manifest}' at index {idx}.")
            seen_ids.add(sid)
            img_raw = it.get("image", "")
            if img_raw:
                img_p = Path(img_raw).as_posix()
                if img_p in seen_images:
                    raise ValueError(f"Duplicate image path '{img_p}' in manifest '{self.manifest}' at index {idx}.")
                seen_images.add(img_p)

        canonical_counts = {
            "sha_a_train_all.jsonl": 300,
            "sha_a_test.jsonl": 182,
            "shb_train_all.jsonl": 400,
            "shb_test.jsonl": 316,
            "ucf_cc_50_all.jsonl": 50,
            "qnrf_train.jsonl": 1201,
            "qnrf_test.jsonl": 334,
            "nwpu_train.jsonl": 3109,
            "nwpu_val.jsonl": 500,
            "nwpu_test.jsonl": 1500,
            "mall_train.jsonl": 800,
            "mall_test.jsonl": 1200,
            "mall_all.jsonl": 2000,
            "ucsd_all.jsonl": 2000,
            "jhu_train.jsonl": 2272,
            "jhu_val.jsonl": 500,
            "jhu_test.jsonl": 1600,
            "jhu_all.jsonl": 4372,
        }
        if self.manifest.name in canonical_counts and len(self.items) != canonical_counts[self.manifest.name]:
            expected_n = canonical_counts[self.manifest.name]
            raise ValueError(
                f"Partition '{self.manifest.name}' must contain exactly {expected_n} images, got {len(self.items)}."
            )

        for it in self.items:
            pts_raw = it.pop("points", [])
            it["points_tensor"] = torch.tensor(pts_raw, dtype=torch.float32).reshape(-1, 2)

        if self.cache_images and preload:
            for i, it in enumerate(self.items):
                p = resolve_image_path(it["image"], data_root=self.root)
                raw_b = p.read_bytes()
                self._raw_bytes_cache[i] = raw_b
                self._raw_bytes_total += len(raw_b)

    def __len__(self) -> int:
        return len(self.items)

    def _load_with_cap_cache(
        self, path: Path, pts: torch.Tensor
    ) -> tuple[Image.Image, torch.Tensor]:
        """Load image with transparent shared disk cap-cache for > max_size images."""
        cache_dir = self._cap_cache_dir
        if cache_dir is not None:
            key = hashlib.md5(f"{path.resolve().as_posix()}|{self.max_size}".encode()).hexdigest()[:16]
            c_jpg = cache_dir / f"{key}.jpg"
            c_sz = cache_dir / f"{key}.sz"
            if c_jpg.is_file() and c_sz.is_file():
                try:
                    w0, h0 = (int(v) for v in c_sz.read_text(encoding="utf-8").split())
                    with Image.open(c_jpg) as img:
                        image = img.convert("RGB")
                    wc, hc = image.size
                    if pts.numel() > 0:
                        in_b = (
                            (pts[:, 0] >= 0.0) & (pts[:, 0] < float(w0)) &
                            (pts[:, 1] >= 0.0) & (pts[:, 1] < float(h0))
                        )
                        pts = pts[in_b]
                        if pts.numel() > 0:
                            pts[:, 0] = ((pts[:, 0] + 0.5) * (wc / float(w0)) - 0.5).clamp(0.0, float(wc) - 1e-4)
                            pts[:, 1] = ((pts[:, 1] + 0.5) * (hc / float(h0)) - 0.5).clamp(0.0, float(hc) - 1e-4)
                    return image, pts
                except Exception:
                    pass

        with Image.open(path) as img:
            image = img.convert("RGB")
        w0, h0 = image.size
        if pts.numel() > 0:
            in_b = (
                (pts[:, 0] >= 0.0) & (pts[:, 0] < float(w0)) &
                (pts[:, 1] >= 0.0) & (pts[:, 1] < float(h0))
            )
            pts = pts[in_b]
        if cache_dir is not None and max(w0, h0) > self.max_size:
            capped, pts = cap_image_resolution(image, pts, max_size=self.max_size)
            image.close()
            image = capped
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                pid = os.getpid()
                tmp_jpg = cache_dir / f"{key}.{pid}.tmp.jpg"
                tmp_sz = cache_dir / f"{key}.{pid}.tmp.sz"
                image.save(tmp_jpg, format="JPEG", quality=95)
                tmp_sz.write_text(f"{w0} {h0}", encoding="utf-8")
                os.replace(tmp_jpg, c_jpg)
                os.replace(tmp_sz, c_sz)
            except OSError:
                pass
        return image, pts

    def __getitem__(self, idx: int) -> dict:
        self._getitem_calls += 1
        if self._getitem_calls % 256 == 0:
            trim_host_memory()
        item = self.items[idx]
        path = resolve_image_path(item["image"], data_root=self.root)
        pts_tensor = item.get("points_tensor")
        if pts_tensor is not None:
            pts = pts_tensor.clone()
        else:
            pts = torch.tensor(item.get("points", []), dtype=torch.float32).reshape(-1, 2)
        if self.cache_images:
            raw_b = self._raw_bytes_cache.get(idx)
            if raw_b is None:
                raw_b = path.read_bytes()
                if self._raw_bytes_total + len(raw_b) <= self._max_cache_bytes:
                    self._raw_bytes_cache[idx] = raw_b
                    self._raw_bytes_total += len(raw_b)
            with io.BytesIO(raw_b) as buf, Image.open(buf) as raw_img:
                image = raw_img.convert("RGB")
            w_img, h_img = image.size
            if pts.numel() > 0:
                in_bounds = (
                    (pts[:, 0] >= 0.0) & (pts[:, 0] < float(w_img)) &
                    (pts[:, 1] >= 0.0) & (pts[:, 1] < float(h_img))
                )
                pts = pts[in_bounds]
        else:
            image, pts = self._load_with_cap_cache(path, pts)

        if self.train:
            image_t, pts = train_transform(
                image,
                pts,
                crop_size=self.crop_size,
                scale_range=self.scale_range,
                hflip_prob=self.hflip_prob,
                brightness_jitter=self.brightness_jitter,
                contrast_jitter=self.contrast_jitter,
                gamma_jitter=self.gamma_jitter,
                random_invert_prob=self.random_invert_prob,
                pad_small_images=self.pad_small_images,
                boundary_margin=self.boundary_margin,
                max_size=self.max_size,
                saturation_jitter=self.saturation_jitter,
                grayscale_prob=self.grayscale_prob,
                random_erasing_prob=self.random_erasing_prob,
                erasing_scale=self.erasing_scale,
                erasing_ratio=self.erasing_ratio,
                erasing_max_patches=self.erasing_max_patches,
                erasing_drop_points=self.erasing_drop_points,
                crowd_aware_crop=self.crowd_aware_crop,
                crowd_aware_prob=self.crowd_aware_prob,
                stratified_crowd_crop=self.stratified_crowd_crop,
                pad_color=(124, 116, 104) if self.norm_mode == "imagenet" else (128, 128, 128),
            )
            image.close()
        else:
            image, pts = cap_image_resolution(image, pts, max_size=self.max_size)
            image_t = TF.to_tensor(image)
            image.close()

        h, w = image_t.shape[-2:]
        target_y = rasterize_points(pts, h, w, stride=self.output_stride)
        image_t = normalize_image(image_t, mode=self.norm_mode)
        return {
            "image": image_t,
            "target_y": target_y,
            "points": pts,
            "id": item.get("id", path.stem),
            "path": str(path),
            "height": h,
            "width": w,
        }


def collate_train(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch], 0),
        "target_y": torch.stack([b["target_y"] for b in batch], 0),
        "points": [b["points"] for b in batch],
        "id": [b["id"] for b in batch],
    }


def collate_eval(batch: list[dict]) -> list[dict]:
    return batch


__all__ = [
    "CrowdManifestDataset",
    "cap_image_resolution",
    "collate_eval",
    "collate_train",
    "compute_manifest_density",
    "normalize_image",
    "rasterize_points",
    "resolve_image_path",
    "resolve_manifest_path",
    "train_transform",
]
