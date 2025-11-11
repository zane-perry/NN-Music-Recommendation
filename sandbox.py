import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import pywt
import numpy as np
from sklearn.metrics import hamming_loss
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import torch.nn.init as init
import torch.nn.functional as F

#TODO
#Prime with extra data
#Initialization weights
#Dropout and Regularization
#Layer architecture
#CNN/RNN
#Number of epochs


# Simple CNN architecture for MFCC features
class CNNBranch(nn.Module):
    def __init__(self, input_channels, output_shape, fc_output=128):
        super(CNNBranch, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.fc_output = fc_output
        self.fc = None
        self.output_layer = nn.Linear(fc_output, output_shape)

    def forward(self, x):
        x = self.features(x)
        if self.fc is None:
            self.fc = nn.Linear(x.view(x.size(0), -1).shape[1], self.fc_output).to(x.device)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        #x = F.dropout(x, p=0.05)  # Dropout for regularization
        x = self.output_layer(x)
        return x

    


def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.constant_(m.bias, 0.0)

        elif isinstance(m, nn.Linear):
            init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.constant_(m.bias, 0.0)

        elif isinstance(m, (nn.LSTM, nn.GRU)):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    init.orthogonal_(param.data)
                elif 'bias' in name:
                    init.constant_(param.data, 0.0)


# Load saved tensors
data = torch.load('./data_tensors.pth')
X_train_mfcc = data['X_train_mfcc']
X_test_mfcc = data['X_test_mfcc']
X_train_extra_mfcc = data['X_train_extra_mfcc']

y_train = data['y_train']
y_test = data['y_test']
y_train_extra = data['y_train_extra']

# Define model parameters
input_shape = X_train_mfcc.shape[1]
output_shape = y_train.shape[1]

# Initialize model, criterion, and optimizer
model = CNNBranch(input_channels=input_shape, output_shape=output_shape, fc_output=128)
init_weights(model)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

losses = []
test_acc = []

# Training loop
num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_mfcc)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
    losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        predictions = torch.sigmoid(model(X_test_mfcc)).round()
        test_hamming_loss = hamming_loss(y_test.numpy(), predictions.numpy())
        test_hamming_accuracy = 1 - test_hamming_loss  # Calculate Hamming accuracy

    test_acc.append(test_hamming_accuracy)

    

# Evaluate
model.eval()
with torch.no_grad():
    predictions = torch.sigmoid(model(X_test_mfcc)).round()
    test_hamming_loss = hamming_loss(y_test.numpy(), predictions.numpy())
    test_hamming_accuracy = 1 - test_hamming_loss  # Calculate Hamming accuracy

print(f"Test Hamming Accuracy: {test_hamming_accuracy:.4f}")

# Plotting loss and accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(losses, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(test_acc, label='Test Accuracy')
plt.title('Test Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()






import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import pywt
import numpy as np
from sklearn.metrics import hamming_loss
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import torch.nn.init as init
import torch.nn.functional as F

# CNN module to extract spatial features from spectrogram-like inputs
class CNNExtractor(nn.Module):
    def __init__(self, input_channels, cnn_output_dim=128):
        super(CNNExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.flatten = nn.Flatten()
        self.fc = None  # will be initialized dynamically
        self.output_dim = cnn_output_dim

    def forward(self, x):
        x = self.features(x)
        if self.fc is None:
            self.fc = nn.Linear(x.view(x.size(0), -1).shape[1], self.output_dim).to(x.device)
        x = self.flatten(x)
        x = F.dropout(x, p=0.05)  # Dropout for regularization
        x = self.fc(x)
        return x


# RNN module to model sequential structure in CNN-extracted features
class RNNBranch(nn.Module):
    def __init__(self, input_size, output_shape, hidden_size=128, num_layers=2, bidirectional=True):
        super(RNNBranch, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                           batch_first=True, bidirectional=bidirectional)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), output_shape)

    def forward(self, x):
        rnn_out, _ = self.rnn(x)
        out = rnn_out[:, -1, :]
        out = self.fc(out)
        return out


# Combined model: CNN → RNN for time-series of spectrogram frames
class CNNRNNBranch(nn.Module):
    def __init__(self, input_channels, seq_len, output_shape, cnn_feature_dim=128):
        super(CNNRNNBranch, self).__init__()
        self.cnn = CNNExtractor(input_channels, cnn_output_dim=cnn_feature_dim)
        self.rnn = RNNBranch(input_size=cnn_feature_dim, output_shape=output_shape)
        self.seq_len = seq_len

    def forward(self, x):
        # x shape: (batch, seq_len, channels, H, W)
        b, t, c, h, w = x.size()
        x = x.view(b * t, c, h, w)  # merge batch and sequence
        cnn_features = self.cnn(x)  # (b * t, cnn_dim)
        cnn_features = cnn_features.view(b, t, -1)  # (batch, seq_len, cnn_dim)
        out = self.rnn(cnn_features)
        return out


# Weight initialization function
def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Linear):
            init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.constant_(m.bias, 0.0)
        elif isinstance(m, (nn.LSTM, nn.GRU)):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    init.orthogonal_(param.data)
                elif 'bias' in name:
                    init.constant_(param.data, 0.0)


# Function to reshape MFCCs to (batch, seq_len, channels, height, width)
def reshape_mfcc_for_cnnrnn(x):
    # Input: (batch, 1, n_mfcc, time_frames)
    b, c, h, t = x.shape
    x = x.permute(0, 3, 1, 2)  # → (batch, time_frames, channels=1, height=n_mfcc)
    return x.unsqueeze(-1)     # → (batch, time_frames, 1, n_mfcc, 1)


# Load saved tensors
data = torch.load('./data_tensors.pth')
X_train_mfcc = data['X_train_mfcc']
X_test_mfcc = data['X_test_mfcc']
X_train_extra_mfcc = data['X_train_extra_mfcc']

y_train = data['y_train']
y_test = data['y_test']
y_train_extra = data['y_train_extra']

# Reshape MFCCs
X_train_seq = reshape_mfcc_for_cnnrnn(X_train_mfcc)
X_test_seq = reshape_mfcc_for_cnnrnn(X_test_mfcc)

# Define model parameters
input_shape = X_train_seq.shape[2]  # should be 1 (channel)
seq_len = X_train_seq.shape[1]      # time frames
output_shape = y_train.shape[1]

# Initialize model, criterion, and optimizer
model = CNNRNNBranch(input_channels=input_shape, seq_len=seq_len, output_shape=output_shape, cnn_feature_dim=128)
init_weights(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

losses = []
test_acc = []

# Training loop
num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_seq)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
    losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        predictions = torch.sigmoid(model(X_test_seq)).round()
        test_hamming_loss = hamming_loss(y_test.numpy(), predictions.numpy())
        test_hamming_accuracy = 1 - test_hamming_loss
    test_acc.append(test_hamming_accuracy)

# Evaluate
model.eval()
with torch.no_grad():
    predictions = torch.sigmoid(model(X_test_seq)).round()
    test_hamming_loss = hamming_loss(y_test.numpy(), predictions.numpy())
    test_hamming_accuracy = 1 - test_hamming_loss

print(f"Test Hamming Accuracy: {test_hamming_accuracy:.4f}")

# Plotting loss and accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(losses, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(test_acc, label='Test Accuracy')
plt.title('Test Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()



"""   File "/Users/zaneperry/Desktop/Classes/Spring 2025/Neural Networks/Final Project/Code/mfcc.py", line 66, in forward
    x = x.view(b * t, c, h, w)  # merge batch and sequence
        ^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead. """