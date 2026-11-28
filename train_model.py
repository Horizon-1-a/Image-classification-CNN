import numpy as np
import torch
from torch import nn
from data import get
from model import CNN
from engine import train_one_model, evaluate, test_phase
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.manual_seed(42)

    train_loader, val_loader, test_loader = get()

    Train_model = CNN(256).to(device)
    best_model = CNN(256).to(device)
    optimizer = torch.optim.SGD(Train_model.parameters(), lr = 0.1)
    loss_fn = nn.CrossEntropyLoss()

    epochs = 30

    best_acc = 0.0

    train_loss = np.array([])
    val_loss = np.array([])


    # train 
    for i in range (epochs):
        Train_model.train()
        print (f'epoch {i}: ')

        train_epochs = 0.0
        train_num = 0

        train_correct = 0
        train_sample = 0

        for x, y_true in train_loader:
            optimizer.zero_grad()
            x, y_true = x.to(device), y_true.to(device)

            z = Train_model(x)
            pred = z.argmax(dim = 1)
            train_correct += (pred == y_true).sum().item()
            train_sample += y_true.size(0)

            train_epochs += train_one_model(z, y_true= y_true, loss_fn= loss_fn, optimizer= optimizer) * y_true.size(0)
            train_num += y_true.size(0)

        #validating 
        res, cur_acc, validate_loss = evaluate(val_dataloader= val_loader, model= Train_model, best_accuracy= best_acc, loss_fn= loss_fn)

        print("    training accuracy: ", train_correct / train_sample)

        val_loss = np.append(val_loss, validate_loss)
        train_loss = np.append(train_loss, train_epochs / train_num)

        if (res != None):
            best_model.load_state_dict(res)
            best_acc = cur_acc

    test_acc = test_phase(model= best_model, test_dataloader= test_loader, device= device)
    print(test_acc)

    epochs = np.arange(1, len(train_loss) + 1)
    # Thiết lập biểu đồ
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_loss, 'bo-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_loss, 'ro--', label='Validation Loss', linewidth=2)

    # Tùy chỉnh giao diện
    plt.title('Biểu đồ hội tụ Loss qua các Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=11)
    plt.savefig('loss_plot.png', dpi=300, bbox_inches='tight')
    print("Đã lưu biểu đồ thành công vào file loss_plot.png!")



if __name__ == "__main__":
    main()

