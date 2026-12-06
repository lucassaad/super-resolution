import copy
import os

import h5py
import numpy as np
import torch
from torch import nn
from torch.backends import cudnn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.super_resolution.model import SRCNN


class Train_Dataset(Dataset):
    def __init__(self, h5_file):
        super(Train_Dataset, self).__init__()
        self.h5_file = h5_file

    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            lr = np.asarray(f['lr'][idx], dtype=np.float32) / 255. # type: ignore
            hr = np.asarray(f['hr'][idx], dtype=np.float32) / 255. # type: ignore
        return lr[np.newaxis], hr[np.newaxis]

    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr']) # type: ignore


class EvalDataset(Dataset):
    def __init__(self, h5_file):
        super().__init__()
        self.h5_file = h5_file

    def __getitem__(self, idx):
        with h5py.File(self.h5_file, 'r') as f:
            lr = np.asarray(f['lr'][str(idx)], dtype=np.float32) / 255.  # type: ignore
            hr = np.asarray(f['hr'][str(idx)], dtype=np.float32) / 255.  # type: ignore
        return lr[np.newaxis], hr[np.newaxis]
    
    def __len__(self):
        with h5py.File(self.h5_file, 'r') as f:
            return len(f['lr'])  # type: ignore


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


if __name__ == "__main__":
    # Parametros
    train_file = "src/super_resolution/hdf5/train.h5"
    eval_file = "src/super_resolution/hdf5/val.h5"
    outputs_dir = "outputs"
    scale = 2
    seed = 67
    learning_rate = 1e-4
    batch_size = 16
    num_workers = 8
    number_of_epochs = 400

    outputs_dir = os.path.join(outputs_dir, 'x{}'.format(scale))
    os.makedirs(outputs_dir, exist_ok=True)

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(seed)

    # Modelo
    model = SRCNN().to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam([
        {"params": model.conv1.parameters()},
        {"params": model.conv2.parameters()},
        {"params": model.conv3.parameters(), 'lr': learning_rate * 0.1},
    ], lr=learning_rate)

    # Dados
    train_dataset = Train_Dataset(train_file)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    eval_dataset = EvalDataset(eval_file)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=1)

    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_psnr = 0

    # Treino
    for epoch in range(number_of_epochs):
        model.train()
        epoch_losses = Average()

        with tqdm(total=(len(train_dataset) - len(train_dataset) % batch_size)) as prog:
            prog.set_description('epoch: {}/{}'.format(epoch, number_of_epochs - 1))

            for inputs, labels in train_dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                preds = model(inputs)
                loss = loss_function(preds, labels)

                epoch_losses.update(loss.item(), len(inputs))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                prog.set_postfix(loss='{:.6f}'.format(epoch_losses.avg))
                prog.update(len(inputs))

        torch.save(
            model.state_dict(),
            os.path.join(outputs_dir, 'epoch_{}.pth'.format(epoch))
        )

        # Avaliação
        model.eval()
        epoch_psnr = Average()

        for inputs, labels in eval_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                preds = model(inputs).clamp(0.0, 1.0)

            epoch_psnr.update(psnr(preds, labels).item(), len(inputs))

        print('eval psnr: {:.2f}'.format(epoch_psnr.avg))

        if epoch_psnr.avg > best_psnr:
            best_epoch = epoch
            best_psnr = epoch_psnr.avg
            best_weights = copy.deepcopy(model.state_dict())
    print('best epoch: {}, psnr: {:.2f}'.format(best_epoch, best_psnr))
    torch.save(best_weights, os.path.join(outputs_dir, 'best.pth'))

