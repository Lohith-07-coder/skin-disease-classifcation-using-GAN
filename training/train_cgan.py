import os
import torch
import torch.nn as nn
from models.cgan import Generator, Discriminator
from utils.config import Config
from utils.helpers import save_model, save_generated_images

def train_cgan(dataloader):
    # Initialize models
    generator = Generator(Config.LATENT_DIM, Config.NUM_CLASSES, Config.IMG_SIZE, Config.CHANNELS).to(Config.DEVICE)
    discriminator = Discriminator(Config.NUM_CLASSES, Config.IMG_SIZE, Config.CHANNELS).to(Config.DEVICE)
    
    # Loss function
    adversarial_loss = nn.BCELoss()
    
    # Optimizers
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=Config.CGAN_LR, betas=(Config.CGAN_B1, Config.CGAN_B2))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=Config.CGAN_LR, betas=(Config.CGAN_B1, Config.CGAN_B2))
    
    print("Starting cGAN training...")
    for epoch in range(Config.CGAN_EPOCHS):
        for i, (imgs, labels) in enumerate(dataloader):
            batch_size = imgs.shape[0]
            
            # Adversarial ground truths
            valid = torch.ones(batch_size, 1, requires_grad=False).to(Config.DEVICE)
            fake = torch.zeros(batch_size, 1, requires_grad=False).to(Config.DEVICE)
            
            # Configure input
            real_imgs = imgs.to(Config.DEVICE)
            labels = labels.to(Config.DEVICE)
            
            # -----------------
            #  Train Generator
            # -----------------
            optimizer_G.zero_grad()
            
            # Sample noise and labels as generator input
            z = torch.randn(batch_size, Config.LATENT_DIM).to(Config.DEVICE)
            gen_labels = torch.randint(0, Config.NUM_CLASSES, (batch_size,)).to(Config.DEVICE)
            
            # Generate a batch of images
            gen_imgs = generator(z, gen_labels)
            
            # Loss measures generator's ability to fool the discriminator
            validity = discriminator(gen_imgs, gen_labels)
            g_loss = adversarial_loss(validity, valid)
            
            g_loss.backward()
            optimizer_G.step()
            
            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()
            
            # Loss for real images
            validity_real = discriminator(real_imgs, labels)
            d_real_loss = adversarial_loss(validity_real, valid)
            
            # Loss for fake images
            validity_fake = discriminator(gen_imgs.detach(), gen_labels)
            d_fake_loss = adversarial_loss(validity_fake, fake)
            
            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) / 2
            
            d_loss.backward()
            optimizer_D.step()
            
            if i % 100 == 0:
                print(f"[Epoch {epoch}/{Config.CGAN_EPOCHS}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")
                
        # Save generated images for visual inspection
        if epoch % 10 == 0:
            sample_z = torch.randn(Config.NUM_CLASSES, Config.LATENT_DIM).to(Config.DEVICE)
            sample_labels = torch.arange(0, Config.NUM_CLASSES).to(Config.DEVICE)
            gen_imgs_sample = generator(sample_z, sample_labels)
            save_generated_images(gen_imgs_sample.data, os.path.join(Config.PROCESSED_DIR, f"cgan_samples_epoch_{epoch}.png"), nrow=Config.NUM_CLASSES)
            
    # Save models
    save_model(generator, os.path.join(Config.BASE_DIR, 'saved_models', 'generator.pth'))
    save_model(discriminator, os.path.join(Config.BASE_DIR, 'saved_models', 'discriminator.pth'))
    print("cGAN Training complete!")
