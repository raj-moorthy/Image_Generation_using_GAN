import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets, utils
from torchvision.utils import save_image

# ======================
# Dataset Loader
# ======================
def get_dataloader(image_dir, batch_size=64):
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # normalize to [-1, 1]
    ])

    dataset = datasets.ImageFolder(root=image_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

# ======================
# Generator
# ======================
class Generator(nn.Module):
    def __init__(self, noise_dim=100, img_channels=3, feature_g=64):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(noise_dim, feature_g * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_g * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(feature_g * 8, feature_g * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_g * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(feature_g * 4, feature_g * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_g * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(feature_g * 2, feature_g, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_g),
            nn.ReLU(True),
            nn.ConvTranspose2d(feature_g, img_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

# ======================
# Discriminator
# ======================
class Discriminator(nn.Module):
    def __init__(self, img_channels=3, feature_d=64):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, feature_d, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_d, feature_d * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_d * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_d * 2, feature_d * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_d * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_d * 4, feature_d * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_d * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_d * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ======================
# Training Loop
# ======================
def train_gan(image_dir, epochs=10, batch_size=64, noise_dim=100, lr=0.0002):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataloader = get_dataloader(image_dir, batch_size)

    generator = Generator(noise_dim).to(device)
    discriminator = Discriminator().to(device)

    criterion = nn.BCELoss()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(16, noise_dim, 1, 1, device=device)

    for epoch in range(epochs):
        for i, (imgs, _) in enumerate(dataloader):
            real = imgs.to(device)
            batch_size = real.size(0)
            noise = torch.randn(batch_size, noise_dim, 1, 1, device=device)
            fake = generator(noise)

            # Train Discriminator
            optimizer_d.zero_grad()
            label_real = torch.ones(batch_size, device=device)
            label_fake = torch.zeros(batch_size, device=device)

            output_real = discriminator(real).view(-1)
            loss_d_real = criterion(output_real, label_real)

            output_fake = discriminator(fake.detach()).view(-1)
            loss_d_fake = criterion(output_fake, label_fake)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_d.step()

            # Train Generator
            optimizer_g.zero_grad()
            output = discriminator(fake).view(-1)
            loss_g = criterion(output, label_real)  # want fake → real
            loss_g.backward()
            optimizer_g.step()

            if i % 50 == 0:
                print(f"Epoch [{epoch}/{epochs}] Batch {i}/{len(dataloader)} \
                      Loss D: {loss_d.item():.4f}, Loss G: {loss_g.item():.4f}")

        save_image(generator(fixed_noise).detach(), f"output_epoch_{epoch}.png", normalize=True)

# ======================
# Run Training
# ======================
if __name__ == "__main__":
    train_gan(
        image_dir="102flowers",   
        epochs=50,
        batch_size=64,
        noise_dim=100,
        lr=0.0002
    )
