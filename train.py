import numpy as np
import torch
from torch import nn
from src.data import get
from src.model import CNN
from src.engine import train_one_model, evaluate, test_phase
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.manual_seed(42)
    epochs = 30

    train_loader, val_loader, test_loader = get()

    Trained_model = CNN(256).to(device)
    best_model = CNN(256).to(device)
    optimizer = torch.optim.SGD(Trained_model.parameters(), lr = 0.1)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0

    train_acc = []
    val_acc = []
    train_loss = np.array([])
    val_loss = np.array([])


    # train 
    for i in range (epochs):
        Trained_model.train()

        #variables for information saving
        train_loss_epoch = 0.0
        train_num = 0

        train_correct = 0
        train_sample = 0


        for x, y_true in train_loader:
            optimizer.zero_grad()
            x, y_true = x.to(device), y_true.to(device)

            train_loss_epoch += train_one_model(z, y_true= y_true, loss_fn= loss_fn, optimizer= optimizer) * y_true.size(0)
            train_num += y_true.size(0)

            z = Trained_model(x)
            pred = z.argmax(dim = 1)
            train_correct += (pred == y_true).sum().item()
            train_sample += y_true.size(0)


        #validating 
        res_model, val_acc_epoch, validate_loss = evaluate(val_dataloader= val_loader, model= Trained_model, best_accuracy= best_acc, loss_fn= loss_fn)


        #saving information & best model
        train_acc_epoch = train_correct / train_sample
        train_acc = np.append(train_acc, train_acc_epoch)
        val_acc = np.append(val_acc, val_acc_epoch)

        val_loss = np.append(val_loss, validate_loss)
        train_loss = np.append(train_loss, train_loss_epoch / train_num)

        if (res_model is not None):
            best_model.load_state_dict(res_model)
            best_acc = val_acc_epoch

    torch.save(best_model.state_dict(), "best_model.pth")
    test_acc = test_phase(model= best_model, test_dataloader= test_loader, device= device)
    print(test_acc)



if __name__ == "__main__":
    main()

