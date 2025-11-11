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



#Simple CNN for dwt and stft features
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
    

class CNNExtractor(nn.Module):
    def __init__(self, input_channels, cnn_output_dim=128):
        super(CNNExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        self.flatten = nn.Flatten()
        self.fc = None
        self.output_dim = cnn_output_dim

    def forward(self, x):
        x = self.features(x)
        if self.fc is None:
            self.fc = nn.Linear(x.view(x.size(0), -1).shape[1], self.output_dim).to(x.device)
        x = self.flatten(x)
        #x = F.dropout(x, p=0.1)  # Dropout for regularization
        x = self.fc(x)
        return x

# ---------------------- Transformer Decoder ----------------------
class TransformerDecoder(nn.Module):
    def __init__(self, input_size, output_shape, seq_len, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.1):
        super(TransformerDecoder, self).__init__()
        self.input_proj = nn.Linear(input_size, input_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(input_size, output_shape)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer_encoder(x)
        out = x.mean(dim=1)  # global average pooling
        out = self.output_layer(out)
        return out

# ---------------------- Combined CNN → Transformer Model ----------------------
class CNNTransformerBranch(nn.Module):
    def __init__(self, input_channels, seq_len, output_shape, cnn_feature_dim=128):
        super(CNNTransformerBranch, self).__init__()
        self.cnn = CNNExtractor(input_channels, cnn_output_dim=cnn_feature_dim)
        self.transformer = TransformerDecoder(
            input_size=cnn_feature_dim,
            output_shape=output_shape,
            seq_len=seq_len
        )
        self.seq_len = seq_len

    def forward(self, x):
        b, t, c, h, w = x.size()
        x = x.reshape(b * t, c, h, w)
        cnn_out = self.cnn(x)               # (b * t, cnn_dim)
        cnn_out = cnn_out.view(b, t, -1)    # (b, t, cnn_dim)
        #cnn_out = F.dropout(cnn_out, p=0.1)  # Dropout for regularization
        out = self.transformer(cnn_out)
        return out
    

class MultiModalAttentionModel(nn.Module):
    def __init__(self, dwt_shape, stft_shape, mfcc_channels, mfcc_seq_len, output_shape, cnn_feature_dim=128):
        super(MultiModalAttentionModel, self).__init__()

        # CNN branches for DWT and STFT
        self.dwt_branch = CNNBranch(input_channels=dwt_shape[0], output_shape=cnn_feature_dim, fc_output=cnn_feature_dim)
        self.stft_branch = CNNBranch(input_channels=stft_shape[0], output_shape=cnn_feature_dim, fc_output=cnn_feature_dim)

        # CNN+Transformer for MFCC
        self.mfcc_branch = CNNTransformerBranch(
            input_channels=mfcc_channels,
            seq_len=mfcc_seq_len,
            output_shape=cnn_feature_dim,
            cnn_feature_dim=cnn_feature_dim
        )

        # Attention over [DWT | STFT | MFCC]
        self.attn = nn.MultiheadAttention(embed_dim=cnn_feature_dim, num_heads=4, batch_first=True)

        # Final classification layer
        self.classifier = nn.Sequential(
            nn.Linear(cnn_feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, output_shape)
        )

    def forward(self, x_dwt, x_stft, x_mfcc):
        # x_dwt: (B, C, H, W)
        # x_stft: (B, C, H, W)
        # x_mfcc: (B, T, 1, H, 1)

        dwt_out = self.dwt_branch(x_dwt)       # (B, F)
        stft_out = self.stft_branch(x_stft)    # (B, F)
        mfcc_out = self.mfcc_branch(x_mfcc)    # (B, F)

        # Stack for attention: (B, 3, F)
        multimodal_features = torch.stack([dwt_out, stft_out, mfcc_out], dim=1)

        # Self-attention across modalities
        attended, _ = self.attn(multimodal_features, multimodal_features, multimodal_features)  # (B, 3, F)
        fused = attended.mean(dim=1)  # (B, F)

        return self.classifier(fused)  # (B, output_shape)

    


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

# ---------------------- Reshape Function ----------------------
def reshape_mfcc_for_cnn_transformer(x):
    # Input: (batch, 1, n_mfcc, time_frames)
    b, c, h, t = x.shape
    x = x.permute(0, 3, 1, 2)  # (batch, time_frames, 1, n_mfcc)
    return x.unsqueeze(-1)     # (batch, time_frames, 1, n_mfcc, 1)

# ---------------------- Load Data ----------------------
data = torch.load('./data_tensors.pth')
X_train_mfcc = reshape_mfcc_for_cnn_transformer(data['X_train_mfcc'])
X_test_mfcc = reshape_mfcc_for_cnn_transformer(data['X_test_mfcc'])
X_train_extra_mfcc = reshape_mfcc_for_cnn_transformer(data['X_train_extra_mfcc'])


X_train_dwt = data['X_train_dwt']
X_test_dwt = data['X_test_dwt']
X_train_extra_dwt = data['X_train_extra_dwt']


X_train_stft = data['X_train_stft']
X_test_stft = data['X_test_stft']
X_train_extra_stft = data['X_train_extra_stft']


y_train = data['y_train']
y_test = data['y_test']
y_train_extra = data['y_train_extra']


input_shape = X_train_stft.shape[1]
output_shape = y_train.shape[1]


# ---------------------- Instantiate the Model ----------------------
model = MultiModalAttentionModel(
    dwt_shape=X_train_dwt.shape[1:],        # (C, H, W)
    stft_shape=X_train_stft.shape[1:],      # (C, H, W)
    mfcc_channels=X_train_mfcc.shape[2],    # 1
    mfcc_seq_len=X_train_mfcc.shape[1],     # time steps
    output_shape=output_shape,
    cnn_feature_dim=128
)

init_weights(model)

# ---------------------- Training Setup ----------------------
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam([
    {'params': model.dwt_branch.parameters(), 'lr': 0.001},
    {'params': model.stft_branch.parameters(), 'lr': 0.001},
    {'params': model.mfcc_branch.parameters(), 'lr': 0.001}
])


losses = []
test_acc = []

start = time.time()
num_epochs = 30

# ---------------------- Training Loop ----------------------
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_dwt, X_train_stft, X_train_mfcc)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
    losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        predictions = torch.sigmoid(model(X_test_dwt, X_test_stft, X_test_mfcc)).round()
        acc = 1 - hamming_loss(y_test.numpy(), predictions.numpy())
        test_acc.append(acc)

end = time.time()
print(f"Training Time: {end - start:.2f} seconds")

# ---------------------- Final Evaluation ----------------------
model.eval()
with torch.no_grad():
    predictions = torch.sigmoid(model(X_test_dwt, X_test_stft, X_test_mfcc)).round()
    final_acc = 1 - hamming_loss(y_test.numpy(), predictions.numpy())
print(f"Test Hamming Accuracy: {final_acc:.4f}")

# ---------------------- Plot ----------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(losses, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(test_acc, label='Test Accuracy')
plt.title('Test Hamming Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()


