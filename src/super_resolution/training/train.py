import os
import torch
from pathlib import Path

from torch import nn
from torch.backends import cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from super_resolution.models.srcnn import SRCNN
from super_resolution.utils import (
    TrainDataset,
    EvalDataset, 
    Average, 
    psnr
)

DATA_DIR = Path(__file__).resolve().parents[3]
TRAIN = DATA_DIR / "data" / "processed" / "train.h5"
VAL = DATA_DIR / "data" / "processed" / "val.h5"
OUT = DATA_DIR / "results" / "x2"

def save_checkpoint(path, model, optimizer, epoch, best_psnr):

    checkpoint = {
        'epoch': epoch,
        'best_psnr': best_psnr,
        'model_state_dict': {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        'optimizer_state_dict': optimizer.state_dict()
    }

    torch.save(checkpoint, path)


if __name__ == "__main__":
#     # Parametros
    seed = 67
    learning_rate = 1e-4
    batch_size = 16
    num_workers = 8
    number_of_epochs = 10

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(OUT / "checkpoints", exist_ok=True)
    checkpoint_path = OUT / "checkpoints" / "best.pth"

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f'Device: {device}')
    print(f'Batch size: {batch_size}')

    # Modelo e otimizador
    model = SRCNN().to(device)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam([
        {"params": model.conv1.parameters()},
        {"params": model.conv2.parameters()},
        {
            "params": model.conv3.parameters(),
            "lr": learning_rate * 0.1
        },
    ], lr=learning_rate)


    # Carregar checkpoint anterior
    best_psnr = float('-inf')
    best_epoch = 0

    if os.path.isfile(checkpoint_path):

        print("Loading previous checkpoint...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        # Compatibilidade com o antigo best.pth,
        # que armazenava somente o state_dict.
        if 'model_state_dict' in checkpoint:

            model.load_state_dict(
                checkpoint['model_state_dict']
            )

            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(
                    checkpoint['optimizer_state_dict']
                )

            best_psnr = checkpoint.get('best_psnr', float('-inf'))
            best_epoch = checkpoint.get('epoch', 0)

        else:
            model.load_state_dict(checkpoint)

        print(f'Previous best PSNR: {best_psnr:.2f}')

    else:
        print("No checkpoint found. Starting from scratch.")

    # Dados

    train_dataset = TrainDataset(TRAIN)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True
    )

    eval_dataset = EvalDataset(VAL)

    eval_dataloader = DataLoader(
        dataset=eval_dataset,
        batch_size=1
    )

    print(f'Train samples: {len(train_dataset)}')
    print(f'Eval samples: {len(eval_dataset)}')

    # Avaliação inicial do checkpoint
    model.eval()
    initial_psnr = Average()

    with torch.no_grad():

        for inputs, labels in eval_dataloader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            preds = model(inputs).clamp(0.0, 1.0)

            initial_psnr.update(
                psnr(preds, labels).item(),
                len(inputs)
            )

    print(f'Initial PSNR: {initial_psnr.avg:.2f}')

    # Preserva o melhor valor conhecido
    best_psnr = max(best_psnr, initial_psnr.avg)

    # Loop de treinamento
    for epoch in range(number_of_epochs):
        model.train()
        epoch_losses = Average()

        total_samples = (
            len(train_dataset) -
            len(train_dataset) % batch_size
        )

        with tqdm(total=total_samples) as prog:

            prog.set_description(
                f'Epoch: {epoch + 1}/{number_of_epochs}'
            )

            for inputs, labels in train_dataloader:

                inputs = inputs.to(
                    device, non_blocking=True
                )

                labels = labels.to(
                    device, non_blocking=True
                )

                preds = model(inputs)

                loss = loss_function(preds, labels)

                optimizer.zero_grad(set_to_none=True)

                loss.backward()
                optimizer.step()

                epoch_losses.update(
                    loss.item(), len(inputs)
                )

                prog.set_postfix(
                    loss=f'{epoch_losses.avg:.6f}'
                )

                prog.update(len(inputs))

        # Avaliação
        model.eval()
        epoch_psnr = Average()

        with torch.no_grad():

            for inputs, labels in eval_dataloader:

                inputs = inputs.to(device)
                labels = labels.to(device)

                preds = model(inputs).clamp(0.0, 1.0)

                epoch_psnr.update(
                    psnr(preds, labels).item(),
                    len(inputs)
                )

        print(
            f'Epoch {epoch + 1} | '
            f'Loss: {epoch_losses.avg:.6f} | '
            f'PSNR: {epoch_psnr.avg:.2f}'
        )

        # Salvar somente quando melhorar
        if epoch_psnr.avg > best_psnr:

            best_psnr = epoch_psnr.avg
            best_epoch = epoch + 1

            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                best_epoch,
                best_psnr
            )

            print('New best model!')

    print('Training finished.')
    print(f'Best epoch: {best_epoch}')
    print(f'Best PSNR: {best_psnr:.2f}')
    print(f'Checkpoint: {checkpoint_path}')
