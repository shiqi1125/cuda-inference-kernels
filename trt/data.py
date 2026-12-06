"""Image loading and preprocessing shared by calibration and evaluation.

Validation data is expected in ImageFolder layout (one directory per class,
sorted class names map to ImageNet indices), e.g. the standard
`val/n01440764/*.JPEG` arrangement.
"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# vit_base_patch16_224 (augreg) uses mean = std = 0.5.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

PREPROCESS = transforms.Compose([
    transforms.Resize(248, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

EXTENSIONS = {".jpeg", ".jpg", ".png"}


class ImageDir(Dataset):
    """Images under root; label is the index of the parent directory."""

    def __init__(self, root, limit=None):
        root = Path(root)
        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.items = []
        if classes:
            for idx, name in enumerate(classes):
                for f in sorted((root / name).iterdir()):
                    if f.suffix.lower() in EXTENSIONS:
                        self.items.append((f, idx))
        else:  # flat directory of unlabeled images (calibration)
            self.items = [(f, -1) for f in sorted(root.iterdir())
                          if f.suffix.lower() in EXTENSIONS]
        if limit is not None:
            # spread the subset over all classes rather than taking the first few.
            step = max(1, len(self.items) // limit)
            self.items = self.items[::step][:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return PREPROCESS(Image.open(path).convert("RGB")), label


def loader(root, batch_size, limit=None, workers=8):
    return DataLoader(ImageDir(root, limit), batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=True, drop_last=False)


def to_device(batch, dtype=torch.float32):
    images, labels = batch
    return images.cuda(non_blocking=True).to(dtype), labels
