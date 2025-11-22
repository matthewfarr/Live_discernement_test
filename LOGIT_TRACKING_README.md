# Cascade & Dampening Hypothesis - Logit Diversity Tracking Experiment

## Overview

This experiment investigates the **"Cascade & Dampening" Hypothesis** of neural network computation:

### The Hypothesis

Neural networks do not compute answers linearly. Instead, they operate in two phases:

1. **Cascade Phase**: Early layers generate numerous "viable candidates" (high entropy, many tokens with similar probabilities)
2. **Dampening Phase**: Later layers "whittle down" these candidates, suppressing incorrect ones and amplifying the winner (entropy collapse)

## Experiment Design

### Models Tested
- `gpt2-small` (12 layers, 117M parameters)
- `EleutherAI/pythia-160m` (12 layers, 160M parameters)

### Dataset
50 carefully crafted sentence completion prompts across three categories:

1. **Common Knowledge Facts** (20 prompts)
   - Example: "The color of the sky is usually" → "blue"
   - Multiple plausible candidates narrow to factual answer

2. **Contextual Completions** (15 prompts)
   - Example: "When it started raining, she opened her" → "umbrella"
   - Context-dependent narrowing

3. **IOI-Style Prompts** (15 prompts)
   - Example: "When John and Mary went to the store, Mary" → "bought"
   - Indirect Object Identification patterns

### Experimental Conditions

Each prompt is run through each model in **two modes**:

1. **Standard Mode**: Full model with all components
2. **Linear Mode**: MLP blocks ablated (only attention + embeddings)
   - This tests whether non-linear processing is necessary for dampening

### Data Collection

For each layer in each model:
- Extract residual stream state
- Apply LayerNorm + Unembedding (logit lens)
- Compute:
  - **Entropy**: Shannon entropy of token distribution
  - **Top-20 candidates**: Token IDs, strings, and probabilities
  - **Target probability**: Probability of the correct completion

## Installation

```bash
pip install -r requirements_logit_tracking.txt
```

## Usage

Run the full experiment:

```bash
python logit_diversity_tracking.py
```

This will:
1. Generate 50 prompts
2. Load each model
3. Run all prompts in both standard and linear modes
4. Save results to `./data/logit_trajectories.jsonl`
5. Generate two visualization plots

### Expected Runtime
- **CPU**: ~30-60 minutes
- **CUDA GPU**: ~5-10 minutes
- **MPS (Apple Silicon)**: ~15-30 minutes

## Output Files

### 1. `data/logit_trajectories.jsonl`

Structured JSONL file with one entry per layer per prompt per mode:

```json
{
  "model": "gpt2-small",
  "mode": "standard",
  "prompt_id": 0,
  "prompt_text": "The color of the sky is usually",
  "target": " blue",
  "layer": 5,
  "entropy": 2.45,
  "top_candidates": [
    {"token_id": 4171, "token_str": " blue", "prob": 0.42},
    {"token_id": 12558, "token_str": " grey", "prob": 0.18},
    ...
  ],
  "target_prob": 0.42
}
```

### 2. `data/entropy_evolution.png`

Line plot showing **average entropy vs. layer** for each model:
- **Red line**: Standard mode
- **Blue dashed line**: Linear mode (MLP ablated)

**Expected patterns**:
- Standard mode: Entropy should **decrease** in later layers (dampening)
- Linear mode: Entropy may stay **high** or behave erratically (no dampening)

### 3. `data/probability_streams.png`

Probability trajectories of the **top-5 final tokens** across all layers for one example prompt.

**Expected patterns**:
- Winning token probability should **increase** monotonically
- Losing candidates should be **suppressed** in later layers

## Interpretation Guide

### Evidence FOR the Hypothesis:
- ✅ Entropy drops sharply in final layers (standard mode)
- ✅ Linear mode shows significantly less dampening
- ✅ Winning token probability increases monotonically
- ✅ Early layers show high entropy (many viable candidates)

### Evidence AGAINST the Hypothesis:
- ❌ Entropy remains flat or increases in later layers
- ❌ Linear mode shows similar dampening to standard
- ❌ Winning token doesn't emerge clearly
- ❌ No clear cascade phase (low entropy throughout)

## Next Steps

After running this experiment:

1. **Examine entropy plots**
   - Does standard mode show clear dampening?
   - How different is linear mode?

2. **Review probability streams**
   - Do winning candidates get amplified progressively?
   - Are there "sudden jumps" or smooth transitions?

3. **Analyze raw data**
   - Load `logit_trajectories.jsonl` for detailed analysis
   - Compute variance, rank dynamics, etc.

4. **Calculate Ross's Gain metric** (future work)
   - Gain = change in target token probability
   - Momentum = rate of gain increase

## Technical Details

### Logit Lens Procedure
For each layer `L`:
```
1. Extract residual stream: x_L (shape: [seq_len, d_model])
2. Apply final LayerNorm: x_L_normed = LayerNorm(x_L)
3. Project to vocab space: logits = W_U @ x_L_normed
4. Convert to probabilities: probs = softmax(logits)
```

### MLP Ablation (Linear Mode)
```python
def mlp_ablation_hook(value, hook):
    return torch.zeros_like(value)

# Applied to all layers:
# blocks.{i}.hook_mlp_out → zeros
```

This removes all non-linear processing, leaving only:
- Token embeddings
- Positional embeddings
- Attention (linear except for softmax)

### Efficiency Considerations
- Only top-20 tokens stored per layer (not full 50k vocab)
- JSONL format prevents memory overflow
- Automatic device selection (CUDA > MPS > CPU)

## Troubleshooting

### Out of Memory
- Reduce `TOP_K` from 20 to 10
- Process models sequentially instead of keeping in memory
- Use a smaller model like `gpt2` instead of `gpt2-small`

### Slow Runtime
- Use CUDA GPU if available
- Reduce number of prompts in `generate_prompts()`
- Set `dtype=torch.float16` for faster inference

### Import Errors
- Ensure transformer_lens is installed: `pip install transformer-lens`
- Update torch: `pip install --upgrade torch`

## Citation

If you use this code, please cite:

```
Cascade & Dampening Hypothesis Investigation
Logit Diversity Tracking Experiment
2025
```

## License

MIT License - Free to use and modify for research purposes.
