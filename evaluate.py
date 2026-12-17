import torch
from torch import nn
from src.model import CNN
from src.data import get
from src.engine import evaluate
from pathlib import Path
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_loader, val_loader, test_loader = get()

model = CNN(256).to(device)
model.load_state_dict(torch.load("results/mnist_cnn/best_model.pth", map_location= device))
loss_fn = nn.CrossEntropyLoss()

model.eval()
acc_list = []
shift_list = []
with torch.no_grad():
    for s in [0, 2, 4, 6]:
        test_acc, _ = evaluate(model= model, dataloader= test_loader, loss_fn= loss_fn, device= device, signal= s)
        acc_list.append(test_acc)
        shift_list.append(s)
        
out_dir = Path("results/mnist_cnn")
out_dir.mkdir(parents= True, exist_ok= True)
history = {
    "test_acc" : acc_list, 
    "shift_num" : shift_list
}
with open(out_dir/"shift_pixel.json", "w", encoding= "utf-8") as f:
    json.dump(history, f, indent= 2)


    