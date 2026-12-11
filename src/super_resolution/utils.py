import os
import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def rgb2y(i):
    if isinstance(i, np.ndarray):
        # faixa limitada entre 16-235
        return 16. + (65.738 * i[:, :, 0] + 129.057 * i[:, :, 1] + 25.064 * i[:, :, 2]) / 256.
    else:
        raise Exception("Unkown type", type(i))


def to_gray(img):
    img = np.array(img).astype(np.float32)
    img = rgb2y(img)

    return img


def downsample(img):
    img = img.resize((img.width // 2, img.height // 2), resample=Image.Resampling.BICUBIC)

    return img


def upsample(img):
    img = img.resize((img.width * 2, img.height * 2), resample=Image.Resampling.BICUBIC)

    return img


class TrainDataset(Dataset):
    def __init__(self, h5_file):
        super().__init__()

        self.h5_file = h5_file
        self._file = None
        self._pid = None

        with h5py.File(self.h5_file, 'r') as f:
            self.length = len(f['lr']) # type: ignore

    def _get_file(self):
        pid = os.getpid()

        if self._file is None or self._pid != pid:
            if self._file is not None:
                self._file.close()

            self._file = h5py.File(self.h5_file, 'r')
            self._pid = pid

        return self._file

    def __getitem__(self, idx):
        f = self._get_file()

        lr = np.asarray(f['lr'][idx], dtype=np.float32) / 255. # type: ignore
        hr = np.asarray(f['hr'][idx], dtype=np.float32) / 255. # type: ignore

        return lr[np.newaxis], hr[np.newaxis]

    def __getitems__(self, indices):
        f = self._get_file()

        indices = np.asarray(indices)
        order = np.argsort(indices)
        sorted_indices = indices[order]

        lr = np.asarray(f['lr'][sorted_indices], dtype=np.float32) / 255. # type: ignore

        hr = np.asarray(f['hr'][sorted_indices], dtype=np.float32) / 255. # type: ignore

        inverse_order = np.argsort(order)

        lr = lr[inverse_order]
        hr = hr[inverse_order]

        return [
            (lr[i][np.newaxis], hr[i][np.newaxis])
            for i in range(len(indices))
        ]

    def __len__(self):
        return self.length

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None
        state['_pid'] = None
        return state


class EvalDataset(Dataset):
    def __init__(self, h5_file):
        super().__init__()

        self.h5_file = h5_file
        self._file = None
        self._pid = None

        with h5py.File(self.h5_file, 'r') as f:
            self.length = len(f['lr']) # type: ignore

    def _get_file(self):
        pid = os.getpid()

        if self._file is None or self._pid != pid:
            if self._file is not None:
                self._file.close()

            self._file = h5py.File(self.h5_file, 'r')
            self._pid = pid

        return self._file

    def __getitem__(self, idx):
        f = self._get_file()

        lr = np.asarray(f['lr'][str(idx)], dtype=np.float32) / 255. # type: ignore

        hr = np.asarray(f['hr'][str(idx)], dtype=np.float32) / 255. # type: ignore

        return lr[np.newaxis], hr[np.newaxis]

    def __len__(self):
        return self.length

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'] = None
        state['_pid'] = None
        return state


class Average:
    """Média acumulada (para loss e PSNR)."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.sum = 0
        self.count = 0
        self.avg = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def psnr(img1, img2):
    """PSNR para imagens normalizadas em 0-1."""
    return 10. * torch.log10(1. / torch.mean((img1 - img2) ** 2))
