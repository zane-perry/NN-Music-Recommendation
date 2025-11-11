import torch
import numpy as np
import matplotlib.pyplot as plt
import random

# Load saved tensors
data = torch.load('./data_tensors.pth')

# Visualize random MFCC feature
idx_mfcc = random.randint(0, data['X_train_mfcc'].shape[0] - 1)
plt.figure(figsize=(10, 4))
plt.imshow(data['X_train_mfcc'][idx_mfcc][0].numpy(), aspect='auto', origin='lower', cmap='viridis')
cbar = plt.colorbar()
cbar.set_label('MFCC Magnitude')  # Label for the heat scale
plt.title(f'MFCC')
plt.xlabel('Time Frames')
plt.ylabel('MFCC Coefficients')
plt.tight_layout()
plt.show()

# Visualize random DWT feature (as wavelet spectrogram)
idx_dwt = random.randint(0, data['X_train_dwt'].shape[0] - 1)
plt.figure(figsize=(10, 4))
plt.imshow(data['X_train_dwt'][idx_dwt][0].numpy(), aspect='auto', origin='lower', cmap='plasma')
cbar = plt.colorbar()
cbar.set_label('Wavelet Coefficient Magnitude')  # Label for the heat scale
plt.title(f'DWT Spectrogram')
plt.xlabel('Time')
plt.ylabel('Wavelet Scale')
plt.tight_layout()
plt.show()

# Visualize random STFT feature (as traditional spectrogram)
idx_stft = random.randint(0, data['X_train_stft'].shape[0] - 1)
plt.figure(figsize=(10, 4))
plt.imshow(data['X_train_stft'][idx_stft][0].numpy(), aspect='auto', origin='lower', cmap='magma')
cbar = plt.colorbar()
cbar.set_label('STFT Magnitude')  # Label for the heat scale
plt.title(f'STFT Spectrogram')
plt.xlabel('Time Frames')
plt.ylabel('Frequency Bins')
plt.tight_layout()
plt.show()
