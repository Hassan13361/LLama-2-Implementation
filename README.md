# LLaMA 2 7B — From-Scratch PyTorch Implementation

## Architecture

![LLaMA 2 Architecture](architecture.png)

A from-scratch implementation of the **LLaMA 2 7B architecture using PyTorch**, focused on understanding the internal workings of Large Language Models and performing inference with pretrained model weights.

The complete model architecture was implemented manually rather than using an existing LLaMA implementation. After building the architecture, pretrained LLaMA 2 7B weights were obtained from Hugging Face and loaded into the custom implementation to generate text.

**No model training or fine-tuning was performed.** The project focuses entirely on architectural implementation, pretrained weight integration, and inference.

## Project Highlights

- Implemented the LLaMA 2 7B architecture from scratch using PyTorch.
- Created model configuration using Python `dataclasses`.
- Implemented RMSNorm manually.
- Implemented Rotary Positional Embeddings (RoPE) and manually precomputed frequency values.
- Built the Transformer attention and feed-forward components.
- Loaded pretrained LLaMA 2 7B weights from Hugging Face.
- Implemented autoregressive text generation using Top-p (Nucleus) Sampling.
- Performed inference without model parallelism or distributed execution.

## Architecture

LLaMA 2 is a decoder-only Transformer architecture designed for autoregressive language modeling.

The implementation consists of the following major components:

### 1. Token Embeddings

Converts input token IDs into dense vector representations that serve as input to the Transformer layers.

### 2. RMS Normalization

Implemented Root Mean Square Layer Normalization (RMSNorm) from scratch.

It normalizes hidden representations using their root mean square and applies learnable scaling parameters.

### 3. Self-Attention Mechanism

Implemented the attention mechanism using Query, Key, and Value projections.

The attention operation allows each token to attend to previous tokens through causal masking, enabling autoregressive generation.

### 4. Rotary Positional Embeddings (RoPE)

Implemented RoPE to incorporate positional information into Query and Key representations.

Rather than loading positional frequency values from the pretrained checkpoint, I calculated and precomputed them manually using the RoPE formulation.

This helped me understand how positional information is incorporated into the attention mechanism.

### 5. SwiGLU Feed-Forward Network

Implemented the SwiGLU activation-based feed-forward network used in LLaMA 2.

It provides gated nonlinear transformations within each Transformer block.

### 6. Residual Connections

Implemented residual connections throughout the Transformer blocks to preserve information and support stable information flow through the network.

### 7. Output Projection

The final hidden representations are projected into vocabulary-sized logits, which are used to determine the probability distribution of the next token.

## Pretrained Weight Integration

After implementing the complete architecture, I downloaded the pretrained **LLaMA 2 7B weights from Hugging Face** and integrated them into my custom PyTorch model.

The weight-loading process involved mapping pretrained parameters to their corresponding layers in my implementation.

This allowed the custom-built architecture to perform inference using the knowledge already encoded in the pretrained model.

**Important:** The model was not trained or fine-tuned as part of this project. Only pretrained weights were loaded.

## Text Generation — Top-p Sampling

Implemented Top-p (Nucleus) Sampling as the token-selection strategy during text generation.

Instead of always selecting the most probable token, Top-p sampling dynamically selects from the smallest set of tokens whose cumulative probability reaches a specified threshold.

This provides a more flexible and diverse generation process.

The model generates text autoregressively, predicting one token at a time based on the preceding context.

## Project Structure

```text
Llama-2-Implementation/
│
├── model.py
├── inference.py
└── README.md
```

| File | Description |
|---|---|
| `model.py` | Custom LLaMA 2 7B architecture and its components. |
| `inference.py` | Pretrained weight loading and autoregressive text generation. |

## Technologies Used

- **Python** — Core programming language.
- **PyTorch** — Model architecture and tensor operations.
- **Hugging Face** — Accessing pretrained LLaMA 2 7B weights.
- **NumPy** — Numerical computations.

## Implementation Scope

| Component | Implementation |
|---|---|
| Model architecture | Implemented from scratch |
| Model configuration | Python dataclasses |
| RMSNorm | Implemented manually |
| RoPE | Implemented manually |
| RoPE frequencies | Computed and precomputed manually |
| Attention mechanism | Custom PyTorch implementation |
| Feed-forward network | SwiGLU |
| Pretrained parameters | Loaded from Hugging Face |
| Text generation | Autoregressive inference |
| Sampling strategy | Top-p sampling |
| Training | Not performed |
| Fine-tuning | Not performed |
| Model parallelism | Not implemented |
| Distributed inference | Not implemented |

## Learning Outcomes

This project provided practical experience with:

- Understanding the internal architecture of decoder-only Transformers.
- Implementing LLM components from mathematical formulations using PyTorch.
- Understanding RMSNorm and Rotary Positional Embeddings.
- Working with attention mechanisms and autoregressive generation.
- Understanding pretrained checkpoint structures and parameter mapping.
- Integrating pretrained weights into a custom model implementation.
- Exploring inference and sampling strategies used in Large Language Models.

## Acknowledgements

This project was developed as a learning and implementation exercise, with architectural guidance from:

- **Umar Jamil:** [PyTorch LLaMA Implementation](https://github.com/hkproj/pytorch-llama)
- **Meta AI:** [LLaMA 2](https://ai.meta.com/llama/)
- **Hugging Face:** [LLaMA 2 Models](https://huggingface.co/meta-llama)

The pretrained model weights are subject to Meta's [LLaMA 2 Community License](https://github.com/meta-llama/llama/blob/main/LICENSE).

---

**Built from scratch. Powered by pretrained weights. Implemented with PyTorch.**
