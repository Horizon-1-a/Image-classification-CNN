import torch
import copy
from torch import nn

def train_one_model(z, y_true, loss_fn, optimizer):
    loss = loss_fn(z, y_true)
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(model, dataloader, loss_fn, device, signal = None):
    model.eval()

    n_correct = 0
    n_all = 0
    loss_mean = 0.0
    n_iter = 0

    device = next(model.parameters()).device

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)  # Đưa data lên GPU

            if signal is not None:
                x = torch.roll(x, signal, dims= 3)

            logits = model(x)
            loss = loss_fn(logits, y)
            loss_mean += loss.item() * y.size(0)
            n_iter += y.size(0)

            z = torch.argmax(logits, dim=1)
            n_correct += (z == y).sum().item()
            n_all = n_all + y.size(0)

        loss_mean /= n_iter
        eval_acc = n_correct / n_all
        
    return eval_acc, loss_mean
