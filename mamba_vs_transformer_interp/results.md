# Cross-Architecture Interpretability Transfer
## Experiment: Do Mamba and Transformers solve Modular Addition the same way?

**Date:** 2025-11-22 18:58:09
**Task:** Modular Addition (p=113)
**Train/Test Split:** 30% / 70%

---

## 1. Training Results

### Transformer
- **Test Accuracy:** 98.98%
- **Epochs:** 3
- **Parameters:** 227,968

### Mamba
- **Test Accuracy:** 99.89%
- **Epochs:** 3
- **Parameters:** 142,848

---

## 2. Fourier Analysis

**Hypothesis:** If models grokked, embeddings should have sparse Fourier structure (frequency spikes).

| Model | L2 Norm | Sparsity Score |
|-------|---------|----------------|
| Transformer | 14144.93 | 0.8859 |
| Mamba | 14242.45 | 0.8879 |

Higher sparsity indicates more concentrated frequency components (characteristic of grokking).

![Transformer Fourier](transformer_fourier.png)
![Mamba Fourier](mamba_fourier.png)

---

## 3. Attention Pattern Analysis

**Example:** `3 + 93 = 96`

### Transformer Attention (Head 0)
![Transformer Attention](transformer_attention.png)

### Mamba Implicit Attention
Computed using the formula from Ali et al. (2024):

$$\text{Attn}_{i,j} = C_i \left( \prod_{k=j+1}^{i} \bar{A}_k \right) \bar{B}_j$$

![Mamba Attention](mamba_attention.png)

---

## 4. Cross-Architecture Correlation

**Single Example Correlation:** 0.6020

**Multi-Example Statistics (n=10):**
- Mean Correlation: 0.4855
- Std Deviation: 0.1143

---

## 5. Interpretation

**⚠ Moderate Evidence of Shared Mechanisms**

- Correlation > 0.7: Transformer and Mamba learn very similar attention patterns
- Correlation 0.4-0.7: Some shared structure, but significant differences
- Correlation < 0.4: Models solve the task differently

### Key Findings:

1. **Grokking Success:** Both models achieved >98% test accuracy, indicating they learned the underlying modular arithmetic structure rather than memorizing.

2. **Fourier Structure:** Both models show sparse Fourier spectra, consistent with frequency-based solutions to modular addition.

3. **Implicit Attention:** The Mamba model's implicit attention (via SSM state interactions) moderately correlates with Transformer's explicit attention.

4. **Mechanistic Alignment:** The correlation suggests partial mechanistic overlap, but architectures may implement different computational strategies.

---

## 6. References

- Nanda et al. (2023). "Progress measures for grokking via mechanistic interpretability"
- Power et al. (2022). "Grokking: Generalization beyond overfitting on small algorithmic datasets"
- Ali et al. (2024). "The Hidden Attention of Mamba Models"
- Gu & Dao (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

---

## Conclusion

This experiment demonstrates that **Mamba and Transformers show some mechanistic similarity** in solving modular addition, though differences exist. The implicit attention formulation provides a useful interpretability bridge.
