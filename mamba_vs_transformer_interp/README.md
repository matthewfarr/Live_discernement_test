# Cross-Architecture Interpretability Transfer

## Research Question
Do Mamba (SSM-based) and Transformer models solve Modular Addition using the same underlying mechanisms?

## Approach
1. **Train to Grokking**: Train both architectures on modular addition (mod 113) until they achieve >98% generalization
2. **Fourier Analysis**: Check if embeddings show frequency structure (characteristic of grokking)
3. **Implicit Attention**: Extract "attention-like" patterns from Mamba using SSM state interactions
4. **Cross-Architecture Comparison**: Correlate Transformer attention with Mamba implicit attention

## Key Innovation
**Pure PyTorch Mamba Implementation** - No external dependencies, fully interpretable with hooks for extracting:
- Discretized state matrices ($\bar{A}, \bar{B}$)
- Output projection ($C$)
- Hidden states ($h$)

## Files
- `models.py`: Transformer and Mamba implementations
- `train.py`: Training loop with grokking detection
- `interp_utils.py`: Attention extraction and Fourier analysis
- `run_experiment.py`: Full analysis pipeline

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Train both models (may take time - grokking can require 5k+ epochs)
python train.py --model both --epochs 10000

# Run analysis
python run_experiment.py

# View results
cat results.md
```

## Expected Output
- `transformer_grokked.pt`: Trained transformer checkpoint
- `mamba_grokked.pt`: Trained Mamba checkpoint
- `results.md`: Full analysis report
- Attention heatmaps and Fourier visualizations

## Theory

### Implicit Attention (Ali et al. 2024)
The "attention" from position $i$ to position $j$ in Mamba is:

$$\text{Attn}_{i,j} = C_i \left( \prod_{k=j+1}^{i} \bar{A}_k \right) \bar{B}_j$$

This quantifies how input at position $j$ influences output at position $i$ through the SSM state dynamics.
