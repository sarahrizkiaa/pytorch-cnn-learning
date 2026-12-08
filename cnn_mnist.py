import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. SETUP DATASET MNIST (Download otomatis)
transform = transforms.Compose([transforms.ToTensor()])

print("Mengunduh dataset MNIST...")
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Membagi data ke dalam batch (32 gambar sekali proses)
train_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=False)

# 2. STRUKTUR ARSITEKTUR CNN
class CNNMNIST(nn.Module):
    def __init__(self):
        super(CNNMNIST, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.fc1 = nn.Linear(16 * 14 * 14, 64)
        self.fc2 = nn.Linear(64, 10)

        # untuk eksperimen melihat bentuk tensor
        self.print_shape = True

    def forward(self, x):

        if self.print_shape:
            print("Input        :", x.shape)

        x = self.conv1(x)

        if self.print_shape:
            print("After Conv   :", x.shape)

        x = torch.relu(x)

        if self.print_shape:
            print("After ReLU   :", x.shape)

        x = self.pool(x)

        if self.print_shape:
            print("After Pool   :", x.shape)

        x = x.view(-1, 16 * 14 * 14)

        if self.print_shape:
            print("After Flatten:", x.shape)

        x = torch.relu(self.fc1(x))

        if self.print_shape:
            print("After FC1    :", x.shape)

        x = self.fc2(x)

        if self.print_shape:
            print("After FC2    :", x.shape)

        # jangan print terus-menerus pada batch berikutnya
        self.print_shape = False

        return x

# 3. INISIALISASI MODEL, LOSS FUNCTION, & OPTIMIZER
model = CNNMNIST()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. TRAINING LOOP (Latihan 1 Epoch/Putaran)
print("\nMulai Pelatihan AI...")
model.train()
for i, (images, labels) in enumerate(train_loader):
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(images)
    loss = criterion(outputs, labels)
    
    # Backpropagation & Update Weights
    loss.backward()
    optimizer.step()
    
    if (i + 1) % 500 == 0:
        print(f"Batch Ke-{i+1}/{len(train_loader)}, Error (Loss): {loss.item():.4f}")

# 5. UJI AKURASI DENGAN DATA TEST
print("\nMenguji Akurasi Model...")
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"🎉 Akurasi CNN kamu menebak angka tulisan tangan: {(100 * correct / total):.2f}%")

# Tambahkan di baris paling akhir cnn_mnist.py
torch.save(model.state_dict(), 'model_mnist.pth')
print("Model berhasil disimpan ke file 'model_mnist.pth'!")