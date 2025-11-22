#!/usr/bin/env python3
"""
Cascade & Dampening Hypothesis - Logit Diversity Tracking Experiment

This script investigates how neural networks process information across layers
by tracking the evolution of candidate token probabilities and entropy.

Hypothesis:
- Cascade Phase: Early layers generate many viable candidates (high entropy)
- Dampening Phase: Later layers suppress incorrect candidates (entropy collapse)

The experiment compares:
- Standard mode: Full model with MLPs
- Linear mode: Only attention + embeddings (MLPs ablated)
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import warnings

import torch
import numpy as np
from transformer_lens import HookedTransformer
from tqdm import tqdm
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# ============================================================================
# Configuration
# ============================================================================

MODELS = [
    "gpt2-small",
    "EleutherAI/pythia-160m"
]

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

DATA_DIR = Path("./data")
OUTPUT_FILE = DATA_DIR / "logit_trajectories.jsonl"
ENTROPY_PLOT = DATA_DIR / "entropy_evolution.png"
PROB_STREAM_PLOT = DATA_DIR / "probability_streams.png"

TOP_K = 20  # Number of top candidates to track


# ============================================================================
# Prompt Generation
# ============================================================================

def generate_prompts() -> List[Dict[str, Any]]:
    """
    Generate 50 sentence completion prompts where multiple candidates
    are initially plausible but context narrows down to a single answer.

    Returns:
        List of dicts with 'text' and 'target' (expected completion token)
    """
    prompts = []

    # Category 1: Common knowledge facts (20 prompts)
    facts = [
        {"text": "The color of the sky is usually", "target": " blue"},
        {"text": "France's capital city is", "target": " Paris"},
        {"text": "The sun rises in the", "target": " east"},
        {"text": "Water freezes at", "target": " zero"},
        {"text": "The largest ocean on Earth is the", "target": " Pacific"},
        {"text": "The first president of the United States was", "target": " George"},
        {"text": "The chemical symbol for gold is", "target": " Au"},
        {"text": "The tallest mountain in the world is Mount", "target": " Everest"},
        {"text": "The speed of light is approximately", "target": " 300"},
        {"text": "The human body has", "target": " 206"},
        {"text": "The Earth orbits around the", "target": " Sun"},
        {"text": "Photosynthesis occurs in", "target": " plants"},
        {"text": "The currency of Japan is the", "target": " yen"},
        {"text": "William Shakespeare was born in", "target": " Strat"},
        {"text": "The Great Wall is located in", "target": " China"},
        {"text": "Neil Armstrong walked on the", "target": " Moon"},
        {"text": "The Mona Lisa was painted by", "target": " Leonardo"},
        {"text": "The Amazon rainforest is in", "target": " Brazil"},
        {"text": "The smallest prime number is", "target": " 2"},
        {"text": "The Eiffel Tower is in", "target": " Paris"},
    ]
    prompts.extend(facts)

    # Category 2: Contextual completions (15 prompts)
    contextual = [
        {"text": "She picked up the phone and started to", "target": " dial"},
        {"text": "The tired student closed the book and went to", "target": " sleep"},
        {"text": "After running the marathon, he felt extremely", "target": " exhausted"},
        {"text": "The recipe called for sugar, flour, eggs, and", "target": " butter"},
        {"text": "When it started raining, she opened her", "target": " umbrella"},
        {"text": "The baby was crying so the mother began to", "target": " feed"},
        {"text": "He turned the key and the engine started to", "target": " run"},
        {"text": "The student raised their hand to ask a", "target": " question"},
        {"text": "She plugged in the lamp and it began to", "target": " glow"},
        {"text": "The chef tasted the soup and added more", "target": " salt"},
        {"text": "He opened the fridge looking for something to", "target": " eat"},
        {"text": "The dog wagged its tail when it saw its", "target": " owner"},
        {"text": "She looked at the clock and realized she was", "target": " late"},
        {"text": "The flowers need sunlight and", "target": " water"},
        {"text": "He grabbed his coat because it was", "target": " cold"},
    ]
    prompts.extend(contextual)

    # Category 3: IOI-style prompts (15 prompts)
    # Pattern: "When [Name A] and [Name B] [action], [Name B]"
    ioi_templates = [
        {"text": "When John and Mary went to the store, Mary", "target": " bought"},
        {"text": "After Alice and Bob finished dinner, Bob", "target": " paid"},
        {"text": "While Sarah and Mike were studying, Mike", "target": " asked"},
        {"text": "When Emma and James arrived at the party, James", "target": " greeted"},
        {"text": "After Lisa and Tom completed the project, Tom", "target": " submitted"},
        {"text": "When David and Rachel were talking, Rachel", "target": " said"},
        {"text": "While Chris and Anna were working, Anna", "target": " suggested"},
        {"text": "When Peter and Susan met yesterday, Susan", "target": " told"},
        {"text": "After Mark and Jenny left the office, Jenny", "target": " drove"},
        {"text": "When Ryan and Katie were playing, Katie", "target": " won"},
        {"text": "While Ben and Laura were cooking, Laura", "target": " added"},
        {"text": "When Alex and Sophie went shopping, Sophie", "target": " picked"},
        {"text": "After Daniel and Emily studied together, Emily", "target": " understood"},
        {"text": "When Kevin and Jessica were running, Jessica", "target": " stopped"},
        {"text": "While Sam and Nicole were reading, Nicole", "target": " finished"},
    ]
    prompts.extend(ioi_templates)

    return prompts


# ============================================================================
# Logit Lens Utilities
# ============================================================================

def apply_logit_lens(
    model: HookedTransformer,
    residual_stream: torch.Tensor,
    layer_idx: int,
    position: int = -1
) -> torch.Tensor:
    """
    Apply the logit lens: project residual stream to vocabulary space.

    Args:
        model: The transformer model
        residual_stream: Shape [batch, seq, d_model] or [seq, d_model]
        layer_idx: Which layer this residual stream is from
        position: Which position to extract (-1 for last token)

    Returns:
        logits: Shape [vocab_size]
    """
    # Handle batch dimension
    if residual_stream.dim() == 3:
        residual_stream = residual_stream[0]  # Remove batch dim

    # Extract specific position
    residual_at_pos = residual_stream[position]  # Shape: [d_model]

    # Apply final layer norm (if model uses it)
    if hasattr(model, 'ln_final'):
        residual_at_pos = model.ln_final(residual_at_pos)

    # Apply unembedding matrix
    logits = model.unembed(residual_at_pos)  # Shape: [vocab_size]

    return logits


def compute_entropy(probs: torch.Tensor, eps: float = 1e-10) -> float:
    """
    Compute Shannon entropy of a probability distribution.

    H(p) = -sum(p * log(p))

    Args:
        probs: Probability distribution
        eps: Small constant to avoid log(0)

    Returns:
        Entropy value in nats
    """
    # Clamp probabilities to avoid log(0)
    probs_safe = torch.clamp(probs, min=eps)
    entropy = -torch.sum(probs * torch.log(probs_safe))
    return entropy.item()


def extract_top_k(
    logits: torch.Tensor,
    model: HookedTransformer,
    k: int = 20
) -> List[Dict[str, Any]]:
    """
    Extract top-k tokens with their probabilities and decoded strings.

    Args:
        logits: Shape [vocab_size]
        model: Model for token decoding
        k: Number of top candidates to extract

    Returns:
        List of dicts with 'token_id', 'token_str', 'prob'
    """
    probs = torch.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, k)

    candidates = []
    for prob, idx in zip(top_probs, top_indices):
        token_id = idx.item()
        token_str = model.to_string(idx)
        candidates.append({
            "token_id": token_id,
            "token_str": token_str,
            "prob": prob.item()
        })

    return candidates


# ============================================================================
# Experiment Runner
# ============================================================================

def mlp_ablation_hook(value, hook):
    """Hook to zero out MLP outputs for linear-mode."""
    return torch.zeros_like(value)


def run_single_forward_pass(
    model: HookedTransformer,
    prompt: str,
    target_token: str,
    mode: str = "standard"
) -> List[Dict[str, Any]]:
    """
    Run a single forward pass and extract layer-wise logit data.

    Args:
        model: The transformer model
        prompt: Input text
        target_token: Expected completion token
        mode: "standard" or "linear"

    Returns:
        List of data points (one per layer)
    """
    # Tokenize
    tokens = model.to_tokens(prompt)

    # Get target token ID (for tracking its probability)
    target_id = model.to_tokens(target_token, prepend_bos=False)[0, 0].item()

    # Setup hooks for linear mode
    hook_fns = []
    if mode == "linear":
        # Zero out all MLP outputs
        for layer_idx in range(model.cfg.n_layers):
            hook_name = f"blocks.{layer_idx}.hook_mlp_out"
            hook_fns.append((hook_name, mlp_ablation_hook))

    # Run with cache
    with torch.no_grad():
        if hook_fns:
            logits, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: "resid" in name,
                return_type="logits"
            )
            # Apply hooks manually for this run
            for hook_name, hook_fn in hook_fns:
                if hook_name in model.hook_dict:
                    model.add_hook(hook_name, hook_fn)
            logits, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: "resid" in name,
                return_type="logits"
            )
            model.reset_hooks()
        else:
            logits, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: "resid" in name,
                return_type="logits"
            )

    # Extract data for each layer
    layer_data = []

    for layer_idx in range(model.cfg.n_layers + 1):  # +1 for embedding layer
        # Get residual stream at this layer
        if layer_idx == 0:
            # Embedding layer
            resid = cache["hook_embed"]  # or resid_pre for layer 0
        else:
            # After attention and MLP
            resid = cache[f"blocks.{layer_idx - 1}.hook_resid_post"]

        # Apply logit lens
        layer_logits = apply_logit_lens(model, resid, layer_idx)

        # Compute probabilities and entropy
        probs = torch.softmax(layer_logits, dim=-1)
        entropy = compute_entropy(probs)

        # Get top-k candidates
        top_candidates = extract_top_k(layer_logits, model, k=TOP_K)

        # Get target token probability
        target_prob = probs[target_id].item()

        layer_data.append({
            "layer": layer_idx,
            "entropy": entropy,
            "top_candidates": top_candidates,
            "target_prob": target_prob
        })

    return layer_data


def run_experiment(
    model_name: str,
    prompts: List[Dict[str, Any]],
    output_file: Path
):
    """
    Run the full experiment for one model.

    Args:
        model_name: Name of the model to load
        prompts: List of prompt dicts
        output_file: Where to save results
    """
    print(f"\n{'='*70}")
    print(f"Loading model: {model_name}")
    print(f"{'='*70}")

    # Load model
    model = HookedTransformer.from_pretrained(
        model_name,
        device=DEVICE,
        dtype=torch.float32
    )
    model.eval()

    print(f"Model loaded on {DEVICE}")
    print(f"Number of layers: {model.cfg.n_layers}")
    print(f"Vocab size: {model.cfg.d_vocab}")

    # Open output file in append mode
    with open(output_file, 'a') as f:
        # Run each prompt in both modes
        for prompt_idx, prompt_data in enumerate(tqdm(prompts, desc=f"{model_name}")):
            prompt_text = prompt_data["text"]
            target = prompt_data["target"]

            for mode in ["standard", "linear"]:
                try:
                    # Run forward pass
                    layer_data = run_single_forward_pass(
                        model,
                        prompt_text,
                        target,
                        mode=mode
                    )

                    # Save each layer's data
                    for data_point in layer_data:
                        record = {
                            "model": model_name,
                            "mode": mode,
                            "prompt_id": prompt_idx,
                            "prompt_text": prompt_text,
                            "target": target,
                            **data_point
                        }
                        f.write(json.dumps(record) + '\n')

                except Exception as e:
                    print(f"\nError processing prompt {prompt_idx} in {mode} mode: {e}")
                    continue

    # Clean up
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"✓ Completed {model_name}")


# ============================================================================
# Visualization
# ============================================================================

def load_results(filepath: Path) -> List[Dict[str, Any]]:
    """Load results from JSONL file."""
    results = []
    with open(filepath, 'r') as f:
        for line in f:
            results.append(json.loads(line))
    return results


def plot_entropy_evolution(results: List[Dict[str, Any]], output_path: Path):
    """
    Plot average entropy vs layer for standard vs linear modes.

    Expected hypothesis: Standard mode shows entropy collapse (dampening).
    Linear mode stays high or erratic.
    """
    print("\nGenerating entropy evolution plot...")

    # Group by model, mode, and layer
    from collections import defaultdict
    entropy_by_condition = defaultdict(lambda: defaultdict(list))

    for record in results:
        key = (record["model"], record["mode"])
        layer = record["layer"]
        entropy = record["entropy"]
        entropy_by_condition[key][layer].append(entropy)

    # Compute averages
    avg_entropy = {}
    for (model, mode), layer_dict in entropy_by_condition.items():
        layers = sorted(layer_dict.keys())
        avg_ent = [np.mean(layer_dict[l]) for l in layers]
        avg_entropy[(model, mode)] = (layers, avg_ent)

    # Plot
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 5))
    if len(MODELS) == 1:
        axes = [axes]

    for idx, model in enumerate(MODELS):
        ax = axes[idx]

        # Standard mode (red)
        if (model, "standard") in avg_entropy:
            layers, ent = avg_entropy[(model, "standard")]
            ax.plot(layers, ent, 'r-', linewidth=2, label='Standard', marker='o')

        # Linear mode (blue)
        if (model, "linear") in avg_entropy:
            layers, ent = avg_entropy[(model, "linear")]
            ax.plot(layers, ent, 'b--', linewidth=2, label='Linear (MLP Ablated)', marker='s')

        ax.set_xlabel('Layer', fontsize=12)
        ax.set_ylabel('Entropy (nats)', fontsize=12)
        ax.set_title(f'{model}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved entropy plot to {output_path}")
    plt.close()


def plot_probability_streams(results: List[Dict[str, Any]], output_path: Path):
    """
    Plot probability trajectories of top-5 final tokens across layers
    for one specific prompt.
    """
    print("\nGenerating probability stream plot...")

    # Pick one prompt from middle of dataset
    prompt_id = 25

    # Filter to this prompt, standard mode, first model
    model = MODELS[0]
    prompt_data = [
        r for r in results
        if r["model"] == model and r["mode"] == "standard" and r["prompt_id"] == prompt_id
    ]

    if not prompt_data:
        print("Warning: No data found for probability stream plot")
        return

    # Get final layer's top-5 tokens
    final_layer = max(r["layer"] for r in prompt_data)
    final_layer_data = [r for r in prompt_data if r["layer"] == final_layer][0]
    top_5_tokens = [c["token_str"] for c in final_layer_data["top_candidates"][:5]]

    # Track these tokens across all layers
    layers = sorted(set(r["layer"] for r in prompt_data))
    token_trajectories = {token: [] for token in top_5_tokens}

    for layer in layers:
        layer_data = [r for r in prompt_data if r["layer"] == layer][0]
        candidates = {c["token_str"]: c["prob"] for c in layer_data["top_candidates"]}

        for token in top_5_tokens:
            prob = candidates.get(token, 0.0)
            token_trajectories[token].append(prob)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.tab10(range(5))
    for idx, (token, probs) in enumerate(token_trajectories.items()):
        ax.plot(
            layers, probs,
            linewidth=2,
            marker='o',
            label=f'"{token}"',
            color=colors[idx]
        )

    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Probability', fontsize=12)
    prompt_text = prompt_data[0]["prompt_text"]
    ax.set_title(
        f'Probability Trajectories - {model}\nPrompt: "{prompt_text}"',
        fontsize=14,
        fontweight='bold'
    )
    ax.legend(title='Candidate Tokens', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved probability stream plot to {output_path}")
    plt.close()


# ============================================================================
# Main
# ============================================================================

def main():
    print("="*70)
    print("CASCADE & DAMPENING HYPOTHESIS - EXPERIMENT")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Models: {MODELS}")
    print(f"Output directory: {DATA_DIR}")
    print()

    # Create output directory
    DATA_DIR.mkdir(exist_ok=True)

    # Clear previous results
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()
        print(f"✓ Cleared previous results file")

    # Generate prompts
    print("\n" + "="*70)
    print("GENERATING PROMPTS")
    print("="*70)
    prompts = generate_prompts()
    print(f"✓ Generated {len(prompts)} prompts")
    print(f"\nExample prompts:")
    for i in [0, 20, 40]:
        print(f"  {i+1}. \"{prompts[i]['text']}\" → {prompts[i]['target']}")

    # Run experiment for each model
    print("\n" + "="*70)
    print("RUNNING EXPERIMENTS")
    print("="*70)

    for model_name in MODELS:
        try:
            run_experiment(model_name, prompts, OUTPUT_FILE)
        except Exception as e:
            print(f"\n✗ Error with model {model_name}: {e}")
            continue

    # Generate visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)

    results = load_results(OUTPUT_FILE)
    print(f"✓ Loaded {len(results)} data points")

    plot_entropy_evolution(results, ENTROPY_PLOT)
    plot_probability_streams(results, PROB_STREAM_PLOT)

    # Summary
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)
    print(f"Results saved to: {OUTPUT_FILE}")
    print(f"Entropy plot: {ENTROPY_PLOT}")
    print(f"Probability streams: {PROB_STREAM_PLOT}")
    print()
    print("Next steps:")
    print("  1. Examine the entropy evolution plot")
    print("     - Does standard mode show dampening (entropy collapse)?")
    print("     - Does linear mode stay high/erratic?")
    print("  2. Review probability streams")
    print("     - Do winning candidates get amplified in later layers?")
    print("  3. Analyze the JSONL data for detailed trajectories")
    print()


if __name__ == "__main__":
    main()
