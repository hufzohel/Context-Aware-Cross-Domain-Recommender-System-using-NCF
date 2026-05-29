import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("CUDA is available. Using GPU.") 
else:
    print("CUDA is not available. Using CPU.")