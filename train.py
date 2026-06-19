"""
Execution script to demonstrate the structural training loop of FTWM.
This serves as a reference implementation of the training methodology described in the paper.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from ftwm.core.modules import PerturbationEngine, ManifoldGuard

def train_denoiser(z_t: torch.Tensor, z_next_star: torch.Tensor, denoiser: ManifoldGuard, epochs=5, lr=1e-3):
    """
    Trains the Manifold Guard (Denoiser) as a Denoising Autoencoder.
    Loss: L_D = E[|| D_phi(z*_{t+1} + N(0, sigma^2)) - z*_{t+1} ||_2^2]
    """
    optimizer = optim.Adam(denoiser.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    sigma = 0.02
    
    print("--- Training Denoiser ---")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Add isotropic Gaussian noise to target states
        noise = torch.randn_like(z_next_star) * sigma
        noisy_target = z_next_star + noise
        
        # Reconstruct
        reconstructed = denoiser(noisy_target)
        
        loss = criterion(reconstructed, z_next_star)
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}/{epochs} - L_DAE: {loss.item():.6f}")
    return denoiser

def train_perturbation_engine(z_t: torch.Tensor, a_t: torch.Tensor, z_next_star: torch.Tensor, 
                              f_psi: PerturbationEngine, epochs=10, lr=1e-4):
    """
    Trains the Perturbation Engine f_psi to predict state displacements.
    Loss: L_MSE = E[|| f_psi(z_t, a_t) - (z*_{t+1} - z_t) ||_2^2]
    (Note: Contrastive margin loss omitted in this reference mock as it collapsed to 0 variance in paper).
    """
    optimizer = optim.Adam(f_psi.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    target_displacement = z_next_star - z_t
    
    print("--- Training Perturbation Engine ---")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        predicted_displacement = f_psi(z_t, a_t)
        
        loss = criterion(predicted_displacement, target_displacement)
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}/{epochs} - L_MSE: {loss.item():.6f}")
    return f_psi

if __name__ == "__main__":
    print("Initializing structural training loop (Mock Data)...")
    
    latent_dim = 2048
    batch_size = 256
    
    # Mock latent dataset representations
    z_t = torch.randn(batch_size, latent_dim)
    a_t = torch.randint(0, 8, (batch_size,))
    z_next_star = torch.randn(batch_size, latent_dim) # True next states from simulator
    
    denoiser = ManifoldGuard(latent_dim=latent_dim)
    f_psi = PerturbationEngine(latent_dim=latent_dim, action_dim=8)
    
    denoiser = train_denoiser(z_t, z_next_star, denoiser)
    f_psi = train_perturbation_engine(z_t, a_t, z_next_star, f_psi)
    
    print("Training loop structure successfully executed.")
