import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class EggState:
    t_e: float     # Egg temperature (°C)
    t_w: float     # Water temperature (°C)
    p: float       # Pressure (kPa)
    t_elapsed: float # Elapsed time (minutes)
    alpha_w: float # White denaturation (0.0 to 1.0)
    alpha_y: float # Yolk denaturation (0.0 to 1.0)
    xi_salt: float # Salt concentration (g/L)
    xi_shock: int  # Cold shock applied (0 or 1)

class EggWorldEnv:
    """
    Thermodynamic simulator for the EggWorld domain.
    Implements Newton's Law of Cooling and sigmoidal protein denaturation.
    """
    def __init__(self, k_base: float = 0.15):
        self.k_base = k_base
        self.actions = [
            "HEAT_30S", "HEAT_1MIN", "HEAT_2MIN", "HEAT_5MIN", 
            "REMOVE", "COLD_SHOCK", "ADD_SALT", "COVER_POT"
        ]

    def get_initial_state(self) -> EggState:
        return EggState(
            t_e=22.0, t_w=22.0, p=101.3, t_elapsed=0.0,
            alpha_w=0.0, alpha_y=0.0, xi_salt=0.0, xi_shock=0
        )

    def _sigmoidal_denaturation(self, temp: float, t_mid: float, beta: float) -> float:
        """Computes protein denaturation percentage."""
        return 1.0 / (1.0 + math.exp(-(temp - t_mid) / beta))

    def step(self, state: EggState, action: str) -> EggState:
        """Applies an action and advances the thermodynamic state."""
        if action not in self.actions:
            raise ValueError(f"Unknown action: {action}")

        # Copy state for mutation
        ns = EggState(**state.__dict__)
        
        duration = 0.0
        if action == "HEAT_30S":
            duration = 0.5
            ns.t_w = min(100.0, ns.t_w + 10.0) # Simplified heating rule
        elif action == "HEAT_1MIN":
            duration = 1.0
            ns.t_w = min(100.0, ns.t_w + 20.0)
        elif action == "HEAT_2MIN":
            duration = 2.0
            ns.t_w = min(100.0, ns.t_w + 40.0)
        elif action == "HEAT_5MIN":
            duration = 5.0
            ns.t_w = min(100.0, ns.t_w + 80.0)
        elif action == "REMOVE":
            ns.t_w = 22.0
        elif action == "COLD_SHOCK":
            ns.t_w = 0.0
            ns.xi_shock = 1
        elif action == "ADD_SALT":
            ns.xi_salt += 10.0
        elif action == "COVER_POT":
            ns.t_w += 0.5
            self.k_base *= 1.03

        if duration > 0:
            # Analytic solution to dT_e/dt = k(T_w - T_e)
            # T_e(t) = T_w - (T_w - T_e(0)) * exp(-kt)
            ns.t_e = ns.t_w - (ns.t_w - ns.t_e) * math.exp(-self.k_base * duration)
            ns.t_elapsed += duration

            # Update denaturation based on maximum temperature reached
            new_alpha_w = self._sigmoidal_denaturation(ns.t_e, t_mid=71.0, beta=4.5)
            new_alpha_y = self._sigmoidal_denaturation(ns.t_e, t_mid=67.0, beta=2.5)
            
            # Denaturation is irreversible
            ns.alpha_w = max(ns.alpha_w, new_alpha_w)
            ns.alpha_y = max(ns.alpha_y, new_alpha_y)

        return ns

    def verbalize(self, state: EggState) -> str:
        """Converts physical state vector to canonical text description."""
        shock_str = "yes" if state.xi_shock else "no"
        return (f"Egg temp {state.t_e:.1f}°C, Water temp {state.t_w:.1f}°C, "
                f"White denat {state.alpha_w:.2%}, Yolk denat {state.alpha_y:.2%}, "
                f"Time {state.t_elapsed:.1f}m, Salt {state.xi_salt:.1f}g/L, Shocked: {shock_str}.")
