import torch
import torch.nn.functional as F
from typing import List, Tuple

class CEMPlanner:
    """
    Cross-Entropy Method Planner operating purely in the continuous latent space.
    """
    def __init__(self, f_psi, D_phi, num_actions=8, N=1000, H=12, I=3, rho=0.005, epsilon_clip=0.05):
        self.f_psi = f_psi
        self.D_phi = D_phi
        self.num_actions = num_actions
        self.N = N  # Number of parallel rollouts
        self.H = H  # Horizon length
        self.I = I  # Iterations
        self.rho = rho # Elite fraction
        self.epsilon_clip = epsilon_clip
        self.num_elites = max(1, int(self.N * self.rho))

    def _step_latent(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        """Applies perturbation and projection to get next latent state."""
        # 1. Predict displacement
        delta_t = self.f_psi(z_t, a_t)
        
        # 2. Bounded clipping
        norm = torch.norm(z_t, p=2, dim=-1, keepdim=True)
        max_norm = self.epsilon_clip * norm
        delta_norm = torch.norm(delta_t, p=2, dim=-1, keepdim=True)
        clip_factor = torch.clamp(max_norm / (delta_norm + 1e-8), max=1.0)
        delta_t_clipped = delta_t * clip_factor
        
        # 3. Intermediate state
        z_tilde = z_t + delta_t_clipped
        
        # 4. Manifold projection
        z_next = self.D_phi(z_tilde)
        return z_next

    def plan(self, z_start: torch.Tensor, z_goal: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        Executes CEM to find the best action sequence to reach z_goal from z_start.
        Returns: (best_action_sequence, best_cosine_similarity)
        """
        device = z_start.device
        
        # Uniform initial prior over actions
        action_probs = torch.ones((self.H, self.num_actions), device=device) / self.num_actions
        
        best_overall_seq = None
        best_overall_util = -float('inf')

        for iteration in range(self.I):
            # 1. Sample N action sequences from current distribution
            # Shape: (N, H)
            seqs = torch.multinomial(action_probs.view(-1, self.num_actions), 
                                     num_samples=self.N, replacement=True).view(self.H, self.N).t()
            
            # 2. Rollout in latent space
            # Expand z_start to (N, d)
            z_curr = z_start.unsqueeze(0).expand(self.N, -1)
            
            for t in range(self.H):
                a_t = seqs[:, t]
                z_curr = self._step_latent(z_curr, a_t)
            
            # z_curr is now z_H for all N rollouts
            
            # 3. Calculate utility: Cosine similarity to z_goal
            # z_goal shape: (d,)
            utilities = F.cosine_similarity(z_curr, z_goal.unsqueeze(0), dim=-1) # Shape: (N,)
            
            # 4. Select Elites
            elite_utils, elite_indices = torch.topk(utilities, self.num_elites)
            elite_seqs = seqs[elite_indices] # Shape: (num_elites, H)
            
            # Track absolute best
            if elite_utils[0].item() > best_overall_util:
                best_overall_util = elite_utils[0].item()
                best_overall_seq = elite_seqs[0].clone()
            
            # 5. Update distribution (with 15% random mutation as described in paper)
            new_probs = torch.zeros_like(action_probs)
            for t in range(self.H):
                counts = torch.bincount(elite_seqs[:, t], minlength=self.num_actions)
                new_probs[t] = counts.float() / self.num_elites
            
            # Add mutation (Laplace smoothing equivalent)
            mutation_rate = 0.15
            action_probs = (1 - mutation_rate) * new_probs + mutation_rate * (1.0 / self.num_actions)
            
        return best_overall_seq, best_overall_util
