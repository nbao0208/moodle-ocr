import torch.nn as nn

class BidirectionalLSTM(nn.Module):
    def __init__(self, nin, nh, nout):
        super().__init__()
        self.lstm = nn.LSTM(nin, nh, bidirectional=True)
        self.linear = nn.Linear(nh * 2, nout)

    def forward(self, x):
        x, _ = self.lstm(x)  # x: (T, B, H)
        T, B, H = x.shape
        x = x.view(T * B, H)
        x = self.linear(x)
        x = x.view(T, B, -1)
        return x

class CRNN(nn.Module):
    def __init__(self, img_h, nc, nclass, nh):
        super().__init__()
        assert img_h % 16 == 0, 'img_h must be divisible by 16'
        # CNN backbone
        ks = [3, 3, 3, 3, 3, 3, 2] # kernel sizes in each conv layer
        ps = [1, 1, 1, 1, 1, 1, 0] # paddings in each conv layer
        ss = [1, 1, 1, 1, 1, 1, 1] # strides in each conv layer
        nm = [64, 128, 256, 256, 512, 512, 512] # number of feature maps in each conv layer (can known as the number of conv node in each layer)

        cnn = nn.Sequential()
        def conv_relu(i, batch_norm=False):
            nin = nc if i == 0 else nm[i - 1]
            nout = nm[i]
            cnn.add_module(f'conv{i}', nn.Conv2d(nin, nout, ks[i], ss[i], ps[i]))
            if batch_norm:
                cnn.add_module(f'bn{i}', nn.BatchNorm2d(nout))
            cnn.add_module(f'relu{i}', nn.ReLU(inplace=True))

				# pool setting (height, width)
        conv_relu(0)
        cnn.add_module('pool0', nn.MaxPool2d(kernel_size=2, stride=2))
        conv_relu(1)
        cnn.add_module('pool1', nn.MaxPool2d(kernel_size=2, stride=2))
        conv_relu(2, True)
        conv_relu(3)
        cnn.add_module('pool2', nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)))
        conv_relu(4, True)
        conv_relu(5)
        cnn.add_module('pool3', nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)))
        conv_relu(6, True)
        self.cnn = cnn

        # Calculate output width after CNN (for input_lengths)
        self.img_h = img_h
        self.nclass = nclass

        # RNN
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, nh, nh),
            BidirectionalLSTM(nh, nh, nclass)
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.cnn(x)  # (B, 512, H', W')
        x = x.squeeze(2)  # (B, 512, W')
        x = x.permute(2, 0, 1)  # (W', B, 512) → (T, B, C)
        x = self.rnn(x)  # (T, B, nclass)
        return x  # logits, not yet softmax