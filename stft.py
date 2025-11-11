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
import time

#TODO
#Prime with extra data
#Initialization weights
#Dropout and Regularization
#Layer architecture
#CNN/RNN
#Number of epochs


# Simple CNN architecture for stft features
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


# Load saved tensors
data = torch.load('./data_tensors.pth')
X_train_stft = data['X_train_stft']
X_test_stft = data['X_test_stft']
X_train_extra_stft = data['X_train_extra_stft']

y_train = data['y_train']
y_test = data['y_test']
y_train_extra = data['y_train_extra']

# Define model parameters
input_shape = X_train_stft.shape[1]
output_shape = y_train.shape[1]

# Initialize model, criterion, and optimizer
model = CNNBranch(input_channels=input_shape, output_shape=output_shape, fc_output=128)
init_weights(model)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

losses = []
test_acc = []

start = time.time()
# Training loop
num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_stft)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
    losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        predictions = torch.sigmoid(model(X_test_stft)).round()
        test_hamming_loss = hamming_loss(y_test.numpy(), predictions.numpy())
        test_hamming_accuracy = 1 - test_hamming_loss  # Calculate Hamming accuracy

    test_acc.append(test_hamming_accuracy)
end = time.time()
print(f"Training time: {end - start:.2f} seconds")

    

# Evaluate
model.eval()
with torch.no_grad():
    predictions = torch.sigmoid(model(X_test_stft)).round()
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
