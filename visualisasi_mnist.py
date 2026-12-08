import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# 1. LOAD DATASET MNIST UNTUK UJIAN
transform = transforms.Compose([transforms.ToTensor()])
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(dataset=test_dataset, batch_size=10, shuffle=True)

# 2. STRUKTUR MODEL CNN (Harus sama persis dengan yang dilatih sebelumnya)
class CNNMNIST(nn.Module):
    def __init__(self):
        super(CNNMNIST, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 14 * 14, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(-1, 16 * 14 * 14)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Inisialisasi model
model = CNNMNIST()

# LOAD BOBOT HASIL LATIHAN (Biar AI-nya pinter)
model.load_state_dict(torch.load('model_mnist.pth'))
model.eval() # Mode pengujian

# 3. AMBIL 1 BATCH DATA (10 GAMBAR ACAK)
dataiter = iter(test_loader)
images, labels = next(dataiter)

# Minta AI menebak 10 gambar tersebut
with torch.no_grad():
    outputs = model(images)
    _, predictions = torch.max(outputs, 1)

# 4. TAMPILKAN GAMBAR DAN TEBAKAN DENGAN MATPLOTLIB
fig = plt.figure(figsize=(12, 5))

for idx in range(10):
    ax = fig.add_subplot(2, 5, idx + 1, xticks=[], yticks=[])
    
    # Ambil matriks gambar (hapus dimensi channel)
    img = images[idx].squeeze().numpy()
    ax.imshow(img, cmap='gray')
    
    pred = predictions[idx].item()
    target = labels[idx].item()
    
    # Jika tebakan benar diberi warna hijau, jika salah warna merah
    color = "green" if pred == target else "red"
    ax.set_title(f"Pred: {pred} (Asli: {target})", color=color, fontsize=12)

plt.tight_layout()
plt.show()