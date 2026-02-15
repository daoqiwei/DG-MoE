from torchvision import transforms as T

from dassl.data.transforms.transforms import INTERPOLATION_MODES


def build_mid_transform(cfg):
    """
    Mid-strength view for consistency student.
    Keep weak spatial ops and add only mild photometric perturbations.
    """
    interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
    normalize = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)

    return T.Compose(
        [
            T.RandomResizedCrop(
                cfg.INPUT.SIZE,
                scale=cfg.INPUT.RRCROP_SCALE,
                interpolation=interp_mode,
            ),
            T.RandomHorizontalFlip(),
            T.RandomApply(
                [T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02)],
                p=0.5,
            ),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
            T.ToTensor(),
            normalize,
        ]
    )
