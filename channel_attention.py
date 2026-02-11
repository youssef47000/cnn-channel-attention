import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt



#Dataset preparation
# transform = transforms.Compose([transforms.ToTensor()])
# train_data = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
# test_data  = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # pour les 3 canaux RGB
])
train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)


train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

# Visualize a few samples
if True:

    images, labels = next(iter(train_loader))
    print(images.shape)
    plt.figure(figsize=(6,2))
    for i in range(10):
        plt.subplot(1,11,i+1)
        plt.imshow(images[i][0], cmap="gray")
        plt.axis("off")
    plt.show()




class CNN_Base(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.seblock1 = SEBlock(16)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.seblock2 = SEBlock(32)
        self.pool2 = nn.MaxPool2d(2)

        self.fc1 = nn.Linear( 2048,1024)
        self.fc2 = nn.Linear(1024,10)

        self.relu = nn.ReLU()




    def forward(self, x):
         x1 = self.conv1(x)
         x1 = self.relu(x1)
         x1 = self.seblock1(x1) # attention 1
         x1 = self.pool1(x1) # 16

         x2 = self.conv2(x1)
         x2 = self.relu(x2)
         x2 = self.seblock2(x2) # attention 2
         x2 = self.pool2(x2) # 8

         x3 = x2.view(x2.size(0), -1) # 8*8*32


         x4 = self.relu(self.fc1(x3))

         x5 = self.fc2(x4)

         return x5




class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels,reduction, bias=False),
            nn.ReLU(),
            nn.Linear(reduction , channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()  # b=batch size, c = chanel size

        # Squeeze: Perform global average pooling on each channel = a vector of size C.
        y = self.avg_pool(x)  # GAP sortie : (B, C, 1, 1) une valeur pour chaque features selon sa moyenne
        # (B, C, H, W) = (1, 2, 1, 1)

        y = y.view(x.size(0), -1) # FC sortie : (B, C) aplatit

        # A small MLP learns a weight for each channel (values between 0 and 1).
        y = self.fc(y)  # FC

        y = y.view(b, c, 1, 1)
        return x * y  # apply the w

class CNN_SE(nn.Module):
    def __init__(self):
        super().__init__()

        # ----- 1) CNN couche 1 -----
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

        # ----- 2) BLOQUE SELF-ATTENTION -----
        # On convertit chaque channel en un vecteur → embedding_dim = 16
        self.embedding = nn.Linear(1, 128)

        # Multi-head attention sur les channels
        self.attn = nn.MultiheadAttention(embed_dim=128, num_heads=8)

        # ----- 3) CNN couche 2 -----
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # ----- 4) Fully connected -----
        # Après 2 maxpools → image 28 → 14 → 7
        self.fc = nn.Linear(64 * 8 * 8, 10)



    def forward(self, x):

        # ----- STEP 1 : conv1 -----
        x = self.relu(self.conv1(x))   # (B,16,28,28)
        x = self.pool(x)               # (B,16,14,14)

        # ----- STEP 2 : SELF-ATTENTION -----
        # (B, C, H, W) → moyenne spatiale → (B, C)
        x_flat = x.mean(dim=[2, 3])           # (B, 16)

        # On prépare pour MultiHeadAttention (seq_len, batch, embed_dim)
        x_att = x_flat.permute(1, 0).unsqueeze(-1)  # (C,B,1)

        # Embedding linéaire pour obtenir embed_dim=16
        x_att = self.embedding(x_att)               # (C,B,16)

        # Self-attention
        att_out, weights = self.attn(x_att, x_att, x_att)  # (C,B,16)

        # Retour à (B, C)
        att_out = att_out.permute(1, 0, 2).mean(dim=2)      # (B,16)

        # Injection des poids attention dans les features
        x = x + att_out.unsqueeze(-1).unsqueeze(-1)  # broadcast → (B,16,14,14)



        # ----- STEP 3 : conv2 -----
        x = self.relu(self.conv2(x))   # (B,32,14,14)
        x = self.pool(x)               # (B,32,7,7)

        # ----- STEP 4 : FC -----
        x = x.view(x.size(0), -1)      # (B, 32*7*7)
        x = self.fc(x)                 # (B,10)

        return x

def train_model(model, epochs=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")



def evaluate(model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x)
            pred_labels = preds.argmax(dim=1)
            correct += (pred_labels == y).sum().item()
            total += y.size(0)
    acc = correct / total * 100
    print(f"(evaluation) Accuracy: {acc:.2f}%")
    return acc



if __name__ == "__main__":
    # model = CNN_Base()
    # print(model)
    # train_model(model, epochs=15)
    # evaluate(model)

    se_model = CNN_SE()
    print(se_model)

    train_model(se_model, epochs=15)
    evaluate(se_model)
