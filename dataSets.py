import pandas as pd
import torch
import librosa
import pywt
import numpy as np
from sklearn.preprocessing import StandardScaler

# Feature extraction functions
def extract_features_mfcc(song_path, max_pad_len=174):
    audio, sample_rate = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    pad_width = max_pad_len - mfccs.shape[1]
    if pad_width > 0:
        mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :max_pad_len]
    return mfccs


def extract_features_dwt(song_path, wavelet='db4', level=5, max_pad_len=174):
    audio, _ = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    coeffs = pywt.wavedec(audio, wavelet, level=level)
    # create wavelet spectrogram-like representation
    spectrogram = np.vstack([np.pad(c, (0, max_pad_len - len(c)), mode='constant') if len(c) < max_pad_len else c[:max_pad_len] for c in coeffs])
    return spectrogram



def extract_features_stft(song_path, n_fft=2048, hop_length=512, max_pad_len=174):
    audio, sample_rate = librosa.load('../Input Songs/' + song_path + '.mp3', res_type='kaiser_fast')
    stft = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    pad_width = max_pad_len - stft.shape[1]
    if pad_width > 0:
        stft = np.pad(stft, ((0,0),(0,pad_width)), mode='constant')
    else:
        stft = stft[:, :max_pad_len]
    return stft



# Load datasets
data = pd.read_json('./data.json')
extra_data = pd.read_json('./dummy_clustered_data.json')

# Separate test data
test_data = data.sample(n=15, random_state=42)
train_data = data.drop(test_data.index)

# Extract MFCC features
X_train_mfcc = np.array([extract_features_mfcc(song) for song in train_data['input']])
X_test_mfcc = np.array([extract_features_mfcc(song) for song in test_data['input']])
X_train_extra_mfcc = np.array([extract_features_mfcc(song) for song in extra_data['input']])

# Normalize MFCC features per frequency bin
scalers_mfcc = {}
for i in range(X_train_mfcc.shape[1]):
    scalers_mfcc[i] = StandardScaler()
    X_train_mfcc[:, i, :] = scalers_mfcc[i].fit_transform(X_train_mfcc[:, i, :])
    X_test_mfcc[:, i, :] = scalers_mfcc[i].transform(X_test_mfcc[:, i, :])
    X_train_extra_mfcc[:, i, :] = scalers_mfcc[i].transform(X_train_extra_mfcc[:, i, :])

# Add channel dimension
X_train_mfcc = X_train_mfcc[:, np.newaxis, :, :]
X_test_mfcc = X_test_mfcc[:, np.newaxis, :, :]
X_train_extra_mfcc = X_train_extra_mfcc[:, np.newaxis, :, :]

# Extract DWT features
X_train_dwt = np.array([extract_features_dwt(song) for song in train_data['input']])
X_test_dwt = np.array([extract_features_dwt(song) for song in test_data['input']])
X_train_extra_dwt = np.array([extract_features_dwt(song) for song in extra_data['input']])

# Normalize DWT features per frequency band
scalers_dwt = {}
for i in range(X_train_dwt.shape[1]):
    scalers_dwt[i] = StandardScaler()
    X_train_dwt[:, i, :] = scalers_dwt[i].fit_transform(X_train_dwt[:, i, :])
    X_test_dwt[:, i, :] = scalers_dwt[i].transform(X_test_dwt[:, i, :])
    X_train_extra_dwt[:, i, :] = scalers_dwt[i].transform(X_train_extra_dwt[:, i, :])

X_train_dwt = X_train_dwt[:, np.newaxis, :, :]
X_test_dwt = X_test_dwt[:, np.newaxis, :, :]
X_train_extra_dwt = X_train_extra_dwt[:, np.newaxis, :, :]

# Extract STFT features
X_train_stft = np.array([extract_features_stft(song) for song in train_data['input']])
X_test_stft = np.array([extract_features_stft(song) for song in test_data['input']])
X_train_extra_stft = np.array([extract_features_stft(song) for song in extra_data['input']])

# Normalize STFT features per frequency bin
scalers_stft = {}
for i in range(X_train_stft.shape[1]):
    scalers_stft[i] = StandardScaler()
    X_train_stft[:, i, :] = scalers_stft[i].fit_transform(X_train_stft[:, i, :])
    X_test_stft[:, i, :] = scalers_stft[i].transform(X_test_stft[:, i, :])
    X_train_extra_stft[:, i, :] = scalers_stft[i].transform(X_train_extra_stft[:, i, :])

X_train_stft = X_train_stft[:, np.newaxis, :, :]
X_test_stft = X_test_stft[:, np.newaxis, :, :]
X_train_extra_stft = X_train_extra_stft[:, np.newaxis, :, :]



# Extract labels
y_train = np.array(train_data['output'].tolist())
y_test = np.array(test_data['output'].tolist())
y_train_extra = np.array(extra_data['output'].tolist())

# Convert to tensors
X_train_mfcc = torch.tensor(X_train_mfcc, dtype=torch.float32)
X_test_mfcc = torch.tensor(X_test_mfcc, dtype=torch.float32)
X_train_extra_mfcc = torch.tensor(X_train_extra_mfcc, dtype=torch.float32)

X_train_dwt = torch.tensor(X_train_dwt, dtype=torch.float32)
X_test_dwt = torch.tensor(X_test_dwt, dtype=torch.float32)
X_train_extra_dwt = torch.tensor(X_train_extra_dwt, dtype=torch.float32)

X_train_stft = torch.tensor(X_train_stft, dtype=torch.float32)
X_test_stft = torch.tensor(X_test_stft, dtype=torch.float32)
X_train_extra_stft = torch.tensor(X_train_extra_stft, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)
y_train_extra = torch.tensor(y_train_extra, dtype=torch.float32)

# Save the tensors to a file
torch.save({
    'X_train_mfcc': X_train_mfcc,
    'X_test_mfcc': X_test_mfcc,
    'X_train_extra_mfcc': X_train_extra_mfcc,
    'X_train_dwt': X_train_dwt,
    'X_test_dwt': X_test_dwt,
    'X_train_extra_dwt': X_train_extra_dwt,
    'X_train_stft': X_train_stft,
    'X_test_stft': X_test_stft,
    'X_train_extra_stft': X_train_extra_stft,
    'y_train': y_train,
    'y_test': y_test,
    'y_train_extra': y_train_extra
}, './data_tensors.pth')
