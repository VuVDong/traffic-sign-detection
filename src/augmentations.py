"""Data-Centric Albumentations transforms and EDA-derived class groupings.

Centralizes:
1. Custom Albumentations 2.0 pipeline tailored for Vietnam dashcam road conditions:
   - Low-light / dark gamma bias (1.4% of raw images have mean active-area gray <55)
   - Motion blur (moving vehicle / motorbike helmet-cam)
   - Light rain & road shadows
   - CLAHE contrast & JPEG compression artifacts
2. Single-source-of-truth class groups for evaluation & ablation:
   - 20 flip-sensitive directional / odd-even classes (~17.9% of raw boxes)
   - 16 long-tail classes (<100 boxes in raw EDA)
   - 4 cropped single-sign dominant classes (20/100/120 km/h, Stop)
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# Directional and odd/even classes used by EDA and evaluation.
FLIP_SENSITIVE_CLASS_IDS: tuple[int, ...] = (
    1,   # Turn Right Only
    9,   # Double curve first to right
    17,  # No Left Turn
    18,  # No Right Turn
    20,  # No U-Turn and No Left Turn
    21,  # No U-Turn and No Right Turn
    25,  # No Straight and Right Turn
    26,  # No Left or Right Turn
    27,  # Sharp Left Turn
    28,  # Sharp Right Turn
    31,  # No Moto Turn Left
    34,  # Narrow Road Left Side
    35,  # Narrow Road Right Side
    49,  # Keep left
    52,  # Turn Left
    53,  # Turn Right
    66,  # No Parking on Odd Days
    67,  # No Parking on Even Days
    71,  # No U-Turn and Left Turn for Cars
    74,  # No left turn for cars
)

# 16 long-tail classes with < 100 bounding boxes in raw EDA audit
LONG_TAIL_CLASS_IDS: tuple[int, ...] = (
    7,   # Danger (78)
    11,  # Road with Surveillance Camera (35)
    25,  # No Straight and Right Turn (75)
    31,  # No Moto Turn Left (46)
    34,  # Narrow Road Left Side (96)
    43,  # No U-Turn for Cars (88)
    49,  # Keep left (95)
    50,  # Road Work Ahead (65)
    52,  # Turn Left (71)
    53,  # Turn Right (60)
    66,  # No Parking on Odd Days (67)
    67,  # No Parking on Even Days (93)
    68,  # Parking (78)
    71,  # No U-Turn and Left Turn for Cars (72)
    77,  # Uneven road (32)
    81,  # Slippery Road (99)
)

# 4 classes dominated by upscaled single-sign crops (median 400-474 px at 640)
CROPPED_DOMINANT_CLASS_IDS: tuple[int, ...] = (
    58,  # Speed limit 100km/h
    60,  # Speed limit 120km/h
    61,  # Speed limit 20km/h
    64,  # Stop
)


def build_vietnam_road_augmentations(enabled: bool = True) -> list[Any]:
    """Return Albumentations 2.0 transforms passed to Ultralytics `model.train(augmentations=...)`.

    All transforms here are pixel-level (non-spatial) so bounding boxes remain exact
    and directional traffic signs are never horizontally mirrored.
    """
    if not enabled:
        return []

    import albumentations as A

    return [
        # Bias darker (-0.35 to +0.15) to simulate dusk, shade, and night driving (only 1.4% dark raw imgs)
        A.RandomBrightnessContrast(
            brightness_limit=(-0.35, 0.15),
            contrast_limit=(-0.25, 0.25),
            p=0.35,
        ),
        # Non-linear low-light / backlit glare simulation
        A.RandomGamma(gamma_limit=(60, 140), p=0.25),
        # Vehicle / helmet-cam motion blur
        A.MotionBlur(blur_limit=(3, 7), p=0.20),
        # Tropical light rain / overcast haze
        A.RandomRain(
            brightness_coefficient=0.88,
            drop_width=1,
            blur_value=3,
            p=0.10,
        ),
        # Tree / overpass shadows across road signs
        A.RandomShadow(
            shadow_roi=(0.0, 0.2, 1.0, 1.0),
            num_shadows_limit=(1, 2),
            p=0.10,
        ),
        # Local contrast normalization & dashcam JPEG compression artifacts
        A.CLAHE(clip_limit=2.0, p=0.10),
        A.ImageCompression(quality_range=(60, 95), p=0.15),
    ]
