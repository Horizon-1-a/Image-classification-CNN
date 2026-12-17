*CNN for MNIST Image classification

**Datasets:
Data I took from Pytorch MNIST datasets

**Setting:
For model architechture, I use:

Conv2d -> ReLU -> Maxpool -> Conv2d -> ReLU -> Maxpool ----> flatten-> Linear -> ReLU -> Linear

With: 
    - Conv: kernel = 3, stride = 1, padding = 1
    - Maxpool: kernel = 2, stride = 2
    - Linear: Hidden_lay = 256, out = 10

For optimizer and learning rate, there is setting I use:
- SGD with no weight decay, just SGD
- Learning rate: 0.1
