import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

class CVAE(nn.Module):
    def __init__(self, z_dim=16):
        super().__init__()
        self.z_dim = z_dim

        # add 10 label bits so the encoder knows what item it's seeing
        self.enc1 = nn.Linear(784 + 10, 400)
        self.enc_mu = nn.Linear(400, z_dim)
        self.enc_var = nn.Linear(400, z_dim)

        # decoder takes latent vector + class label and outputs 28x28 pixels
        self.dec1 = nn.Linear(z_dim + 10, 400)
        self.dec_out = nn.Linear(400, 784)

    def encode(self, x, y_oh):
        h = F.relu(self.enc1(torch.cat([x, y_oh], dim=1)))
        return self.enc_mu(h), self.enc_var(h)

    def decode(self, z, y_oh):
        h = F.relu(self.dec1(torch.cat([z, y_oh], dim=1)))
        return torch.sigmoid(self.dec_out(h))

    def forward(self, x, y_oh):
        x_flat = x.view(-1, 784)
        mu, logvar = self.encode(x_flat, y_oh)

        # reparameterization trick so gradients can flow through sampling
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)

        recon = self.decode(z, y_oh).view(-1, 1, 28, 28)
        return recon, mu, logvar

def train():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    data = datasets.FashionMNIST("./data", train=True, download=True, transform=transforms.ToTensor())
    loader = DataLoader(data, batch_size=128, shuffle=True)

    model = CVAE(z_dim=16).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 21):
        model.train()
        total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            y_oh = F.one_hot(y, 10).float().to(device)

            recon, mu, logvar = model(x, y_oh)
            bce = F.binary_cross_entropy(recon, x, reduction="sum")
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = bce + kld

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        print(f"epoch {epoch}: loss={total / len(data):.2f}")

    torch.save({"weights": model.state_dict(), "z_dim": 16}, "cvae.pth")

    # save one row per class (8 examples each) for the report
    model.eval()
    with torch.no_grad():
        labels = torch.arange(10, device=device).repeat_interleave(8)
        z = torch.randn(len(labels), 16, device=device)
        imgs = model.decode(z, F.one_hot(labels, 10).float().to(device)).view(-1, 1, 28, 28)
        save_image(imgs, "grid.png", nrow=8)

if __name__ == "__main__":
    train()
