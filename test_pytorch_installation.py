import torch

print("PyTorch Version:", torch.__version__)
print("Apakah GPU (CUDA) tersedia?:", torch.cuda.is_available())

# Buat tensor 2D sederhana (matriks 2x2)
data_tes = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("\nHasil Tes Matriks PyTorch:\n", data_tes)