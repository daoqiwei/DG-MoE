from dassl.data.transforms.transforms import build_transform


def build_strong_transform(cfg):
    """
    Strong view: keep weak spatial ops, insert randaugment, then normalize.
    Must use available choices in dassl/data/transforms/transforms.py (AVAI_CHOICES includes 'randaugment').
    """
    strong_choices = ["random_resized_crop", "random_flip", "randaugment", "normalize"]
    return build_transform(cfg, is_train=True, choices=strong_choices)
