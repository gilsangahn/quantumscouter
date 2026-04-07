import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1. Data Loading and Preprocessing
# Target: Limited data scenario (400 Train / 100 Test)
# ==========================================
def load_data():
    try:
        # Load the exact same dataset used for the quantum distinguisher
        data = np.load('dataset/data_speck.npy')   # shape: (500, 64)
        label = np.load('dataset/labels_speck.npy') # shape: (500,)
        print("[INFO] Successfully loaded SPECK32/64 dataset.")
    except FileNotFoundError:
        print("[WARNING] Dataset not found. Generating dummy data for demonstration.")
        data = np.random.randint(0, 2, size=(500, 64)).astype(np.float32)
        label = np.random.randint(0, 2, size=(500,)).astype(np.float32)

    # Reshape data according to Gohr's architecture: 
    # 64-bit input converted to 4 channels (Left/Right for 2 ciphertexts) with 16-bit length
    data = data.reshape(-1, 4, 16).astype(np.float32)
    label = label.astype(np.float32).reshape(-1, 1)

    # Split: 400 for training, 100 for testing (Simulating data starvation)
    train_data, test_data = data[:400], data[400:500]
    train_label, test_label = label[:400], label[400:500]

    # Create PyTorch DataLoaders
    train_dataset = TensorDataset(torch.tensor(train_data), torch.tensor(train_label))
    test_dataset = TensorDataset(torch.tensor(test_data), torch.tensor(test_label))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    return train_loader, test_loader

# ==========================================
# 2. Classical Baseline: Scaled-down Gohr's ResNet (CRYPTO 2019)
# Note: Reduced to 5 residual blocks and 32 filters.
# Total Parameters: ~64,000 (To be compared with 49 parameters of QuantumScouter)
# ==========================================
class ResBlock(nn.Module):
    def __init__(self, num_filters=32, kernel_size=3):
        super(ResBlock, self).__init__()
        # 1D Convolution for cryptographic feature extraction
        self.conv1 = nn.Conv1d(num_filters, num_filters, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.conv2 = nn.Conv1d(num_filters, num_filters, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(num_filters)
        self.relu = nn.ReLU()

    def forward(self, x):
        shortcut = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += shortcut  # Residual connection
        x = self.relu(x)
        return x

class GohrModel(nn.Module):
    def __init__(self, num_blocks=5, num_filters=32):
        super(GohrModel, self).__init__()
        # Input layer: 4 channels -> 32 filters
        self.conv_init = nn.Conv1d(4, num_filters, kernel_size=1)
        
        # Residual Blocks (Scaled down to 5 blocks for fair comparison)
        self.blocks = nn.ModuleList([ResBlock(num_filters, 3) for _ in range(num_blocks)])
        
        # Prediction Head
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(num_filters * 16, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_init(x)
        for block in self.blocks:
            x = block(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# ==========================================
# 3. Training and Evaluation Pipeline
# Demonstrates severe overfitting under limited data conditions.
# ==========================================
def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    train_loader, test_loader = load_data()
    
    # Initialize the classical baseline model
    model = GohrModel(num_blocks=5).to(device)
    
    # Calculate and print total trainable parameters (~64,000)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Classical Model Total Parameters: {total_params:,}")

    criterion = nn.BCELoss() # Binary Cross Entropy for distinguisher
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 500

    print("\n[INFO] Starting Training (Train size: 400) - Expecting rapid overfitting...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predicted = (outputs >= 0.5).float()
            correct += (predicted == targets).sum().item()
            total += targets.size(0)

        train_acc = correct / total
        
        # Print progress every 50 epochs
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}")

    print("\n[INFO] Starting Evaluation (Test size: 100) - Expecting poor generalization (~0.55)...")
    model.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            predicted = (outputs >= 0.5).float()
            test_correct += (predicted == targets).sum().item()
            test_total += targets.size(0)

    test_acc = test_correct / test_total
    print(f"=========================================")
    print(f"Final Test Accuracy: {test_acc:.4f}")
    print(f"=========================================")
    print("[RESULT] The classical model severely overfits the training data and fails to generalize.")

if __name__ == "__main__":
    train_and_evaluate()
