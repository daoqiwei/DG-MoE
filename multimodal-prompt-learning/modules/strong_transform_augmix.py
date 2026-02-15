import random

import numpy as np
from PIL import Image
from torchvision import transforms as T

from dassl.data.transforms.randaugment import (
    AutoContrast,
    Brightness,
    Color,
    Contrast,
    Equalize,
    Posterize,
    Rotate,
    Sharpness,
    ShearX,
    ShearY,
    Solarize,
    TranslateX,
    TranslateY,
)
from dassl.data.transforms.transforms import INTERPOLATION_MODES


class AugMix:
    def __init__(self, severity=3, width=3, depth=-1, alpha=1.0):
        self.severity = int(np.clip(severity, 1, 10))
        self.width = max(1, int(width))
        self.depth = int(depth)
        self.alpha = float(alpha)
        self.ops = [
            ("AutoContrast", AutoContrast),
            ("Equalize", Equalize),
            ("Posterize", Posterize),
            ("Rotate", Rotate),
            ("Solarize", Solarize),
            ("Color", Color),
            ("Contrast", Contrast),
            ("Brightness", Brightness),
            ("Sharpness", Sharpness),
            ("ShearX", ShearX),
            ("ShearY", ShearY),
            ("TranslateX", TranslateX),
            ("TranslateY", TranslateY),
        ]

    def _severity_to_value(self, op_name):
        s = self.severity / 10.0

        if op_name in ("AutoContrast", "Equalize"):
            return 0
        if op_name == "Posterize":
            return int(np.clip(round(8 - 4 * s), 4, 8))
        if op_name == "Rotate":
            return float(30.0 * s)
        if op_name == "Solarize":
            return int(np.clip(round(256 * (1.0 - s)), 0, 256))
        if op_name in ("Color", "Contrast", "Brightness", "Sharpness"):
            return float(0.1 + 1.8 * s)
        if op_name in ("ShearX", "ShearY"):
            return float(0.3 * s)
        if op_name in ("TranslateX", "TranslateY"):
            return float(0.45 * s)

        return 0

    def _apply_chain(self, image):
        image_aug = image.copy()
        chain_depth = random.randint(1, 3) if self.depth == -1 else max(1, self.depth)

        for _ in range(chain_depth):
            op_name, op_fn = random.choice(self.ops)
            val = self._severity_to_value(op_name)
            if op_name in ("Rotate", "ShearX", "ShearY", "TranslateX", "TranslateY"):
                if random.random() < 0.5:
                    val = -val
            image_aug = op_fn(image_aug, val)

        return image_aug

    def __call__(self, image):
        if image.mode != "RGB":
            image = image.convert("RGB")

        ws = np.random.dirichlet([self.alpha] * self.width).astype(np.float32)
        m = np.float32(np.random.beta(self.alpha, self.alpha))

        image_np = np.asarray(image, dtype=np.float32)
        mix = np.zeros_like(image_np, dtype=np.float32)

        for i in range(self.width):
            aug_np = np.asarray(self._apply_chain(image), dtype=np.float32)
            mix += ws[i] * aug_np

        mixed = (1.0 - m) * image_np + m * mix
        mixed = np.clip(mixed, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(mixed)


def build_strong_transform(cfg, severity=2, width=3, depth=-1, alpha=1.0):
    interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
    normalize = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)

    return T.Compose(
        [
            T.RandomResizedCrop(224, scale=cfg.INPUT.RRCROP_SCALE, interpolation=interp_mode),
            T.RandomHorizontalFlip(),
            AugMix(severity=severity, width=width, depth=depth, alpha=alpha),
            T.ToTensor(),
            normalize,
        ]
    )
