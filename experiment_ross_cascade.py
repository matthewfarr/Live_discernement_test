#!/usr/bin/env python3
"""
Ross Cascade Model Experiment on GPT-2 Small
Testing whether Neural Networks compute via Cascades or Mechanisms
Using the Indirect Object Identification (IOI) task
"""

import os
import json
import warnings
from typing import List, Tuple, Dict
import random

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from transformer_lens import HookedTransformer
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Device selection
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Using device: {DEVICE}")

# Constants
N_PROMPTS = 50
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)


class IOIDataGenerator:
    """Generate Indirect Object Identification prompts with single-token names"""

    def __init__(self, model: HookedTransformer):
        self.model = model
        # Single-token names (verified to be single tokens in GPT-2)
        self.names = ["Mary", "John", "Tom", "Dan", "Kate", "Sarah", "Bob", "Alice",
                      "James", "Emma", "Michael", "Lisa", "David", "Anna", "Paul"]
        self.places = ["store", "park", "school", "office", "mall", "cafe", "museum"]
        self.objects = ["drink", "book", "pen", "gift", "flower", "letter", "phone"]

    def verify_single_token(self, name: str) -> bool:
        """Verify that a name is a single token"""
        tokens = self.model.to_tokens(name, prepend_bos=False)
        return tokens.shape[1] == 1

    def generate_prompts(self, n: int) -> List[Dict]:
        """Generate n IOI prompts"""
        prompts_data = []

        for i in range(n):
            # Sample two different names
            name_a, name_b = random.sample(self.names, 2)
            place = random.choice(self.places)
            obj = random.choice(self.objects)

            # Template: "[Name A] and [Name B] went to the [Place]. [Name B] gave a [Object] to"
            prompt = f"{name_a} and {name_b} went to the {place}. {name_b} gave a {obj} to"

            # The target should be Name A (the indirect object)
            target_name = f" {name_a}"  # Add space for proper tokenization

            # Get target token ID
            target_tokens = self.model.to_tokens(target_name, prepend_bos=False)
            if target_tokens.shape[1] != 1:
                print(f"Warning: Target '{target_name}' is not a single token, skipping")
                continue

            target_id = target_tokens[0, 0].item()

            prompts_data.append({
                'prompt': prompt,
                'target_name': name_a,
                'target_id': target_id,
                'name_a': name_a,
                'name_b': name_b,
                'place': place,
                'object': obj
            })

        return prompts_data


class LogitLensAnalyzer:
    """Phase 1: Find the trigger layer using Logit Lens"""

    def __init__(self, model: HookedTransformer):
        self.model = model
        self.n_layers = model.cfg.n_layers

    def analyze(self, prompts_data: List[Dict]) -> Tuple[int, np.ndarray]:
        """
        Perform logit lens analysis to find the trigger layer
        Returns: (trigger_layer, ranks_per_layer)
        """
        ranks_matrix = []  # Shape: [n_prompts, n_layers]

        print("\n=== Phase 1: Logit Lens Analysis (Finding Trigger Layer) ===")

        for prompt_data in tqdm(prompts_data, desc="Analyzing prompts"):
            prompt = prompt_data['prompt']
            target_id = prompt_data['target_id']

            # Run model with caching
            _, cache = self.model.run_with_cache(prompt)

            ranks = []

            # For each layer, unembed the residual stream
            for layer in range(self.n_layers):
                # Get residual stream at this layer (at the last token position)
                if layer == 0:
                    resid = cache['hook_embed'] + cache['hook_pos_embed']
                else:
                    resid = cache[f'blocks.{layer-1}.hook_resid_post']

                # Get last token position
                last_pos_resid = resid[0, -1, :]  # Shape: [d_model]

                # Unembed to get logits
                logits = last_pos_resid @ self.model.W_U  # Shape: [vocab_size]

                # Get rank of target token
                sorted_indices = torch.argsort(logits, descending=True)
                rank = (sorted_indices == target_id).nonzero(as_tuple=True)[0].item()
                ranks.append(rank)

            ranks_matrix.append(ranks)

        ranks_matrix = np.array(ranks_matrix)  # Shape: [n_prompts, n_layers]

        # Find trigger layer: first layer where median rank < 10
        median_ranks = np.median(ranks_matrix, axis=0)
        trigger_layer = None

        for layer in range(self.n_layers):
            if median_ranks[layer] < 10:
                trigger_layer = layer
                break

        if trigger_layer is None:
            print("Warning: No trigger layer found (median rank never < 10). Defaulting to layer 6.")
            trigger_layer = 6

        print(f"\nTrigger Layer (L_trig): {trigger_layer}")
        print(f"Median ranks per layer: {median_ranks}")

        return trigger_layer, ranks_matrix


class AmplificationAnalyzer:
    """Phase 2: Analyze amplification (gain) in signal strength"""

    def __init__(self, model: HookedTransformer):
        self.model = model
        self.n_layers = model.cfg.n_layers

    def analyze(self, prompts_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate signal strength and gain at each layer
        Returns: (signal_strengths, gains)
        """
        signal_matrix = []  # Shape: [n_prompts, n_layers]

        print("\n=== Phase 2: Amplification Analysis ===")

        for prompt_data in tqdm(prompts_data, desc="Calculating signals"):
            prompt = prompt_data['prompt']
            target_id = prompt_data['target_id']

            # Run model with caching
            _, cache = self.model.run_with_cache(prompt)

            # Get target unembedding direction
            target_direction = self.model.W_U[:, target_id]  # Shape: [d_model]

            signals = []

            # For each layer, project residual stream onto target direction
            for layer in range(self.n_layers):
                if layer == 0:
                    resid = cache['hook_embed'] + cache['hook_pos_embed']
                else:
                    resid = cache[f'blocks.{layer-1}.hook_resid_post']

                last_pos_resid = resid[0, -1, :]  # Shape: [d_model]

                # Project onto target direction
                signal = (last_pos_resid @ target_direction).item()
                signals.append(signal)

            signal_matrix.append(signals)

        signal_matrix = np.array(signal_matrix)  # Shape: [n_prompts, n_layers]

        # Calculate gains: Gain_L = Signal(L) / Signal(L-1)
        gains = np.zeros_like(signal_matrix)
        gains[:, 1:] = signal_matrix[:, 1:] / (signal_matrix[:, :-1] + 1e-8)

        # Average across prompts
        avg_signals = np.mean(signal_matrix, axis=0)
        avg_gains = np.mean(gains, axis=0)

        peak_gain_layer = np.argmax(avg_gains[1:]) + 1
        peak_gain = avg_gains[peak_gain_layer]

        print(f"\nPeak Gain: {peak_gain:.2f} at Layer {peak_gain_layer}")

        return avg_signals, avg_gains


class MomentumTester:
    """Phase 3: Test momentum via ablation experiments"""

    def __init__(self, model: HookedTransformer):
        self.model = model
        self.n_layers = model.cfg.n_layers

    def find_top_heads(self, prompts_data: List[Dict], layer: int, k: int = 5) -> List[int]:
        """
        Find top k attention heads at a given layer that write in the target direction
        """
        head_contributions = np.zeros(self.model.cfg.n_heads)

        for prompt_data in prompts_data[:10]:  # Use subset for efficiency
            prompt = prompt_data['prompt']
            target_id = prompt_data['target_id']

            _, cache = self.model.run_with_cache(prompt)

            # Get target direction
            target_direction = self.model.W_U[:, target_id]

            # Get attention head outputs at this layer
            attn_out = cache[f'blocks.{layer}.attn.hook_result']  # Shape: [batch, pos, n_heads, d_model]
            last_pos_attn = attn_out[0, -1, :, :]  # Shape: [n_heads, d_model]

            # Project each head's output onto target direction
            contributions = last_pos_attn @ target_direction  # Shape: [n_heads]
            head_contributions += contributions.cpu().numpy()

        # Get top k heads
        top_heads = np.argsort(head_contributions)[-k:][::-1].tolist()

        return top_heads

    def ablate_heads(self, prompt: str, layer: int, heads: List[int]) -> torch.Tensor:
        """
        Run model with specified heads ablated (zeroed) at given layer
        Returns final logits
        """
        def ablation_hook(attn_out, hook):
            # attn_out shape: [batch, pos, n_heads, d_model]
            for head in heads:
                attn_out[:, :, head, :] = 0
            return attn_out

        # Run with hook
        logits = self.model.run_with_hooks(
            prompt,
            fwd_hooks=[(f'blocks.{layer}.attn.hook_result', ablation_hook)]
        )

        return logits

    def test_momentum(self, prompts_data: List[Dict], trigger_layer: int) -> Tuple[float, float, float]:
        """
        Test momentum via time-of-intervention ablation
        Returns: (momentum_score, prob_drop_a, prob_drop_b)
        """
        print("\n=== Phase 3: Momentum Test (Ablation) ===")

        # Find top heads at trigger layer and post-trigger layer
        print(f"Finding top 5 heads at Layer {trigger_layer} (Pre-Trigger)...")
        heads_at_trigger = self.find_top_heads(prompts_data, trigger_layer, k=5)

        post_trigger_layer = min(trigger_layer + 4, self.n_layers - 1)
        print(f"Finding top 5 heads at Layer {post_trigger_layer} (Post-Trigger)...")
        heads_post_trigger = self.find_top_heads(prompts_data, post_trigger_layer, k=5)

        print(f"Top heads at L_trig ({trigger_layer}): {heads_at_trigger}")
        print(f"Top heads at L_trig+4 ({post_trigger_layer}): {heads_post_trigger}")

        # Test ablation effects
        prob_drops_a = []
        prob_drops_b = []

        for prompt_data in tqdm(prompts_data[:20], desc="Testing ablations"):  # Use subset
            prompt = prompt_data['prompt']
            target_id = prompt_data['target_id']

            # Baseline (no ablation)
            logits_baseline = self.model(prompt)
            probs_baseline = torch.softmax(logits_baseline[0, -1, :], dim=0)
            prob_baseline = probs_baseline[target_id].item()

            # Condition A: Ablate at trigger layer
            logits_a = self.ablate_heads(prompt, trigger_layer, heads_at_trigger)
            probs_a = torch.softmax(logits_a[0, -1, :], dim=0)
            prob_a = probs_a[target_id].item()
            drop_a = prob_baseline - prob_a
            prob_drops_a.append(drop_a)

            # Condition B: Ablate post-trigger
            logits_b = self.ablate_heads(prompt, post_trigger_layer, heads_post_trigger)
            probs_b = torch.softmax(logits_b[0, -1, :], dim=0)
            prob_b = probs_b[target_id].item()
            drop_b = prob_baseline - prob_b
            prob_drops_b.append(drop_b)

        avg_drop_a = np.mean(prob_drops_a)
        avg_drop_b = np.mean(prob_drops_b)
        momentum_score = avg_drop_a - avg_drop_b

        print(f"\nCondition A (Ablate at L_trig): Avg prob drop = {avg_drop_a:.4f}")
        print(f"Condition B (Ablate post-trigger): Avg prob drop = {avg_drop_b:.4f}")
        print(f"Momentum Score (A - B): {momentum_score:.4f}")

        if momentum_score > 0:
            print("-> POSITIVE: Cascade-like behavior (fragile early, robust later)")
        else:
            print("-> ZERO/NEGATIVE: Mechanism-like behavior (remains fragile)")

        return momentum_score, avg_drop_a, avg_drop_b


class Visualizer:
    """Generate visualizations for the experiment"""

    @staticmethod
    def plot_signal_trajectory(signals: np.ndarray, trigger_layer: int, output_path: str):
        """Plot signal strength vs layer"""
        plt.figure(figsize=(10, 6))
        layers = np.arange(len(signals))

        plt.plot(layers, signals, marker='o', linewidth=2, markersize=6)
        plt.axvline(x=trigger_layer, color='red', linestyle='--', linewidth=2,
                   label=f'Trigger Layer (L={trigger_layer})')

        plt.xlabel('Layer', fontsize=12)
        plt.ylabel('Target Signal Strength', fontsize=12)
        plt.title('Signal Trajectory Across Layers (Logit Lens)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")

    @staticmethod
    def plot_ablation_comparison(drop_a: float, drop_b: float, output_path: str):
        """Plot comparison of ablation effects"""
        plt.figure(figsize=(8, 6))

        conditions = ['Pre-Trigger\n(L_trig)', 'Post-Trigger\n(L_trig+4)']
        drops = [drop_a, drop_b]
        colors = ['#e74c3c', '#3498db']

        bars = plt.bar(conditions, drops, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

        plt.ylabel('Probability Drop', fontsize=12)
        plt.title('Ablation Impact: Pre-Trigger vs Post-Trigger', fontsize=14, fontweight='bold')
        plt.ylim(0, max(drops) * 1.2)

        # Add value labels on bars
        for bar, drop in zip(bars, drops):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{drop:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


class ReportGenerator:
    """Generate experiment report"""

    @staticmethod
    def generate(metrics: Dict, output_path: str):
        """Generate markdown report"""
        report = f"""# Ross Cascade Model Experiment Report

## Experiment Overview
**Task**: Indirect Object Identification (IOI)
**Model**: GPT-2 Small
**Number of Prompts**: {metrics['n_prompts']}
**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Results Summary

### 1. Trigger Layer (The Switch)
- **L_trig**: Layer {metrics['trigger_layer']}
- **Definition**: First layer where median rank of target token < 10
- **Interpretation**: This layer represents the "switch" that initiates the cascade

### 2. Amplification (The Gain)
- **Peak Gain**: {metrics['peak_gain']:.2f}x
- **Peak Gain Layer**: Layer {metrics['peak_gain_layer']}
- **Interpretation**: {'HIGH gain suggests cascade-like amplification' if metrics['peak_gain'] > 5 else 'Moderate gain suggests gradual accumulation'}

### 3. Momentum (Robustness After Trigger)
- **Pre-Trigger Ablation Impact**: {metrics['prob_drop_a']:.4f}
- **Post-Trigger Ablation Impact**: {metrics['prob_drop_b']:.4f}
- **Momentum Score**: {metrics['momentum_score']:.4f}
- **Interpretation**:
  - {'✓ POSITIVE momentum score → Cascade-like behavior' if metrics['momentum_score'] > 0 else '✗ ZERO/NEGATIVE → Mechanism-like behavior'}
  - {'Process becomes more robust after trigger (hard to stop)' if metrics['momentum_score'] > 0 else 'Process remains fragile throughout'}

---

## Ross Cascade Criteria Assessment

| Criterion | Evidence | Verdict |
|-----------|----------|---------|
| **Trigger (Switch-like)** | Clear trigger at Layer {metrics['trigger_layer']} | {'✓ PASS' if metrics['trigger_layer'] < 8 else '~ PARTIAL'} |
| **Amplification (Gain)** | Peak gain of {metrics['peak_gain']:.2f}x | {'✓ PASS' if metrics['peak_gain'] > 5 else '✗ FAIL'} |
| **Momentum (Stable Progression)** | Momentum score: {metrics['momentum_score']:.4f} | {'✓ PASS' if metrics['momentum_score'] > 0.05 else '✗ FAIL'} |

---

## Final Conclusion

"""

        # Determine overall conclusion
        cascade_score = sum([
            1 if metrics['trigger_layer'] < 8 else 0,
            1 if metrics['peak_gain'] > 5 else 0,
            1 if metrics['momentum_score'] > 0.05 else 0
        ])

        if cascade_score >= 2:
            report += """**The evidence suggests GPT-2 Small exhibits CASCADE-LIKE behavior on the IOI task.**

The model shows clear trigger points, amplification of signals, and momentum effects that align with Ross's cascade framework. Once triggered, the computation becomes robust to later interventions, suggesting an "inexorable progression" toward the correct answer.
"""
        else:
            report += """**The evidence suggests GPT-2 Small exhibits MECHANISM-LIKE behavior on the IOI task.**

The model's computation is better characterized by gradual, constitutive processing across layers rather than a discrete cascade. The lack of strong amplification and/or momentum suggests fine-grained component interaction throughout the network.
"""

        report += f"""
---

## Artifacts
- Signal Trajectory Plot: `plot_signal_trajectory.png`
- Ablation Comparison Plot: `plot_ablation_comparison.png`
- Raw Metrics: `metrics.json`

---

*Generated by Ross Cascade Experiment Framework*
"""

        with open(output_path, 'w') as f:
            f.write(report)

        print(f"Saved: {output_path}")


def main():
    """Main experiment pipeline"""

    print("="*60)
    print("ROSS CASCADE MODEL EXPERIMENT")
    print("Testing GPT-2 Small on Indirect Object Identification")
    print("="*60)

    # Load model
    print("\nLoading GPT-2 Small...")
    model = HookedTransformer.from_pretrained("gpt2-small", device=DEVICE)
    print(f"Model loaded. Layers: {model.cfg.n_layers}, Heads: {model.cfg.n_heads}")

    # Generate data
    print(f"\nGenerating {N_PROMPTS} IOI prompts...")
    data_gen = IOIDataGenerator(model)
    prompts_data = data_gen.generate_prompts(N_PROMPTS)
    print(f"Generated {len(prompts_data)} valid prompts")

    if len(prompts_data) == 0:
        print("ERROR: No valid prompts generated. Exiting.")
        return

    # Phase 1: Logit Lens (Find Trigger)
    logit_analyzer = LogitLensAnalyzer(model)
    trigger_layer, ranks_matrix = logit_analyzer.analyze(prompts_data)

    # Phase 2: Amplification
    amp_analyzer = AmplificationAnalyzer(model)
    avg_signals, avg_gains = amp_analyzer.analyze(prompts_data)
    peak_gain_layer = np.argmax(avg_gains[1:]) + 1
    peak_gain = avg_gains[peak_gain_layer]

    # Phase 3: Momentum
    momentum_tester = MomentumTester(model)
    momentum_score, prob_drop_a, prob_drop_b = momentum_tester.test_momentum(
        prompts_data, trigger_layer
    )

    # Save metrics
    metrics = {
        'n_prompts': len(prompts_data),
        'trigger_layer': int(trigger_layer),
        'peak_gain': float(peak_gain),
        'peak_gain_layer': int(peak_gain_layer),
        'momentum_score': float(momentum_score),
        'prob_drop_a': float(prob_drop_a),
        'prob_drop_b': float(prob_drop_b),
    }

    metrics_path = os.path.join(RESULTS_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to: {metrics_path}")

    # Generate visualizations
    print("\n=== Generating Visualizations ===")
    viz = Visualizer()

    signal_plot_path = os.path.join(RESULTS_DIR, 'plot_signal_trajectory.png')
    viz.plot_signal_trajectory(avg_signals, trigger_layer, signal_plot_path)

    ablation_plot_path = os.path.join(RESULTS_DIR, 'plot_ablation_comparison.png')
    viz.plot_ablation_comparison(prob_drop_a, prob_drop_b, ablation_plot_path)

    # Generate report
    print("\n=== Generating Report ===")
    report_path = os.path.join(RESULTS_DIR, 'experiment_report.md')
    ReportGenerator.generate(metrics, report_path)

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print(f"- metrics.json")
    print(f"- plot_signal_trajectory.png")
    print(f"- plot_ablation_comparison.png")
    print(f"- experiment_report.md")
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
