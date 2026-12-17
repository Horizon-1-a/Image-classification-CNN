import numpy as np
import torch
from torch import nn
from src.data import get
from src.model import CNN
from src.engine import train_one_model, evaluate
import copy
from pathlib import Path
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.manual_seed(42)
    epochs = 30
    lr = 0.1
    train_loader, val_loader, test_loader = get()

    model = CNN(256).to(device)
    best_model = CNN(256).to(device)
    best_state = dict()
    optimizer = torch.optim.SGD(model.parameters(), lr = lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0

    train_acc = []
    val_acc = []
    train_loss = np.array([])
    val_loss = np.array([])


    # train 
    for i in range (epochs):
        model.train()

        #variables for information saving
        train_loss_epoch = 0.0
        train_num = 0

        train_correct = 0
        train_sample = 0


        for x, y_true in train_loader:
            optimizer.zero_grad()
            x, y_true = x.to(device), y_true.to(device)

            z = model(x)
            train_loss_epoch += train_one_model(z= z, y_true= y_true, loss_fn= loss_fn, optimizer= optimizer) * y_true.size(0)
            train_num += y_true.size(0)

            pred = z.argmax(dim = 1)
            train_correct += (pred == y_true).sum().item()
            train_sample += y_true.size(0)


        #validating & saving best model
        val_acc_epoch, validate_loss = evaluate(model= model, dataloader= val_loader, loss_fn= loss_fn, device= device)
        if val_acc_epoch > best_acc:
            best_acc = val_acc_epoch
            best_state = copy.deepcopy(model.state_dict())
            best_model.load_state_dict(best_state)

        #saving information
        train_acc_epoch = train_correct / train_sample
        train_acc = np.append(train_acc, train_acc_epoch)
        val_acc = np.append(val_acc, val_acc_epoch)

        val_loss = np.append(val_loss, validate_loss)
        train_loss = np.append(train_loss, train_loss_epoch / train_num)

    test_acc, _= evaluate(model= best_model, dataloader= test_loader, loss_fn=loss_fn, device= device)
    print(test_acc)


    o_dir = Path("results/mnist_cnn")
    o_dir.mkdir(parents= True, exist_ok= True)

    history = {
        "train_loss" : train_loss.tolist(),
        "val_loss" : val_loss.tolist(),
        "train_acc" : train_acc.tolist(), 
        "val_acc" : val_acc.tolist()
    }
    metric = {
        "best_val_acc" : best_acc,
        "test_acc" : test_acc, 
        "num_parameters" : sum(p.numel() for p in model.parameters()), 
        "epochs" : 30, 
        "learning rate" : lr,
        "hidden_size" : 256, 
        "seed" : 42
    }
    with open(o_dir/"history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent= 2)
    with open(o_dir/"metrics.json", "w", encoding="utf-8") as f:
        json.dump(metric, f, indent= 2)

    #saving model   
    torch.save(best_model.state_dict(), o_dir/"best_model.pth")


if __name__ == "__main__":
    main()

