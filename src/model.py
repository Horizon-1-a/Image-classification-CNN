import torch
from torch import nn

class CNN (nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size= 3, padding= 1), 
            nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2, stride= 2), 
            nn.Conv2d(32, 64, kernel_size= 3, padding= 1), 
            nn.ReLU(),
            nn.MaxPool2d(kernel_size= 2, stride = 2), 
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, 1, 28, 28)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(), 
            nn.Linear(in_features= flat, out_features= hidden_size, bias= True), 
            nn.ReLU(), 
            nn.Linear(in_features= hidden_size, out_features= 10, bias= True)
        )   
    def forward(self, x):
        x = self.cnn(x)
        x = self.classifier(x)
        return x
