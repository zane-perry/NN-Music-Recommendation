import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import pywt
import numpy as np
from sklearn.metrics import hamming_loss
from sklearn.preprocessing import StandardScaler

def extract_features_mfcc(song_path, max_pad_len=174):
    audio, sample_rate = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    pad_width = max_pad_len - mfccs.shape[1]
    if pad_width > 0:
        mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :max_pad_len]
    return mfccs.flatten()

# Alternative feature extraction using Discrete Wavelet Transform
def extract_features_dwt(song_path, wavelet='db4', max_coeff_len=7000):
    audio, _ = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    coeffs, _ = pywt.dwt(audio, wavelet)
    coeffs = coeffs[:max_coeff_len] if len(coeffs) > max_coeff_len else np.pad(coeffs, (0, max_coeff_len - len(coeffs)), 'constant')
    return coeffs

# Alternative feature extraction using Short-Time Fourier Transform
def extract_features_stft(song_path, n_fft=2048, hop_length=512, max_pad_len=174):
    audio, sample_rate = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    stft = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    pad_width = max_pad_len - stft.shape[1]
    if pad_width > 0:
        stft = np.pad(stft, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        stft = stft[:, :max_pad_len]
    return stft.flatten()


# Define a simpler neural network module
class CNN(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1_input_size = None  # Placeholder for dynamic calculation
        self.fc1 = None
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        if self.fc1_input_size is None:
            self.fc1_input_size = x.view(x.size(0), -1).shape[1]
            self.fc1 = nn.Linear(self.fc1_input_size, 128)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
# Load datasets
data = pd.read_json('./data.json')
extra_data = pd.read_json('./dummy_clustered_data.json')

# Separate test data
test_data = data.sample(n=15, random_state=42)
data = data.drop(test_data.index)

# Combine and shuffle datasets
combined_data = pd.concat([data, extra_data], ignore_index=True)
combined_data = combined_data.sample(frac=1, random_state=42).reset_index(drop=True)

# Extract features from audio files (assuming input column contains audio file paths)
X_train = np.array([extract_features_mfcc(song).reshape(40, -1) for song in combined_data['input']])
X_test = np.array([extract_features_mfcc(song).reshape(40, -1) for song in test_data['input']])

# Add a channel dimension for CNN input
X_train = X_train[:, np.newaxis, :, :]
X_test = X_test[:, np.newaxis, :, :]

# Normalize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train.reshape(X_train.shape[0], -1)).reshape(X_train.shape)
X_test = scaler.transform(X_test.reshape(X_test.shape[0], -1)).reshape(X_test.shape)

# Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

y_train = np.array(combined_data['output'].tolist())
y_test = np.array(test_data['output'].tolist())

y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# Initialize model, criterion, and optimizer
input_shape = X_train_tensor.shape[1]
output_size = y_train_tensor.shape[1]
model = CNN(input_shape, output_size)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Training loop
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Evaluate using Hamming score
model.eval()
with torch.no_grad():
    logits = model(X_test_tensor)
    y_pred = torch.sigmoid(logits).round()  # Convert logits to binary predictions
    y_pred_np = y_pred.numpy()
    y_test_np = y_test_tensor.numpy()

    hamming_score = 1 - hamming_loss(y_test_np, y_pred_np)

print(f"Hamming Accuracy (score): {hamming_score:.2f}")

