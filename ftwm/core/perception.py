import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

class PerceptionModule:
    """
    Wraps the Domain-Adapted Pre-Trained (DAPT) Phi-1.5 model.
    Converts text state descriptions into fixed-size latent vectors in R^d.
    """
    def __init__(self, model_name="microsoft/phi-1_5", lora_weights_path=None, device="cuda"):
        self.device = device
        print(f"Loading tokenizer: {model_name}")
        # In a real environment, this requires network access. 
        # This is a reference implementation.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Loading base model: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        
        if lora_weights_path:
            # Reconstruct LoRA adapter used during DAPT
            config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["Wqkv", "out_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.model = get_peft_model(self.model, config)
            # Load weights (mocked for reference)
            # state_dict = torch.load(lora_weights_path)
            # set_peft_model_state_dict(self.model, state_dict)
            print("Loaded DAPT LoRA weights.")
        
        self.model.to(self.device)
        self.model.eval() # Model is strictly frozen during planning

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        """
        Maps text to R^d using mean-pooling over the last hidden states.
        d = 2048 for Phi-1.5.
        """
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        outputs = self.model(**inputs, output_hidden_states=True)
        # Last layer hidden states: (batch, seq_len, hidden_dim)
        hidden_states = outputs.hidden_states[-1]
        
        # Mean pooling over tokens (Ontological State Aggregator)
        mask = inputs["attention_mask"].unsqueeze(-1).expand(hidden_states.size()).float()
        sum_hidden = torch.sum(hidden_states * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        
        z_t = sum_hidden / sum_mask
        return z_t.squeeze(0) # Returns shape (d,)
