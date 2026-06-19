import torch
import torch.nn as nn

class PerturbationEngine(nn.Module):
    """
    f_psi: Predicts the latent displacement δ_t given current state z_t and action a_t.
    """
    def __init__(self, latent_dim=2048, action_dim=8, hidden_dim=512):
        super().__init__()
        self.latent_dim = latent_dim
        # We embed the discrete action into a continuous vector of the same dimension
        self.action_embedding = nn.Embedding(action_dim, latent_dim)
        
        # 3-layer MLP with residual connection
        self.fc1 = nn.Linear(latent_dim * 2, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, latent_dim)
        
        self.skip = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        # a_t is tensor of action indices
        a_emb = self.action_embedding(a_t)
        
        # Concat state and action
        x = torch.cat([z_t, a_emb], dim=-1)
        
        h1 = self.relu(self.ln1(self.fc1(x)))
        h2 = self.relu(self.ln2(self.fc2(h1))) + self.skip(h1)
        delta_t = self.fc3(h2)
        
        return delta_t

class ManifoldGuard(nn.Module):
    """
    D_phi: The Denoiser. Projects perturbed states back onto the valid semantic manifold.
    """
    def __init__(self, latent_dim=2048, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, z_tilde: torch.Tensor) -> torch.Tensor:
        return self.net(z_tilde)

class PhysicsProbe(nn.Module):
    """
    Diagnostic network to test if physical parameters (alpha_w, alpha_y) 
    can be linearly/non-linearly recovered from the latent manifold.
    """
    def __init__(self, latent_dim=2048, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.Sigmoid() # alpha values are [0, 1]
        )

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.net(z_t)
