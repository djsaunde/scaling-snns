# Spiking Neural Network Training Scripts

This directory contains training scripts for spiking neural networks using FSDP2 (Fully Sharded Data Parallel 2.0).

## Scripts

### `mlp.py` - Spiking MLP for MNIST Classification
- Simple Multi-Layer Perceptron with spiking neurons
- Trains on MNIST digit classification
- Supports FSDP2, DDP, and single-GPU training modes

### `spiking_transformer.py` - Spiking Transformer for Language Modeling
- Transformer architecture with spiking neurons
- Trains on synthetic text data for next-token prediction
- Includes spiking multi-head attention and feed-forward layers

## Usage

### Single GPU Training
```bash
# Spiking Transformer (recommended for quick testing)
python spiking_transformer.py --training-mode single-gpu --max-steps 1000 --batch-size 8 --dataset-size 1000

# With text generation every 100 steps
python spiking_transformer.py --training-mode single-gpu --max-steps 1000 --generate-frequency 100 --generate-prompts "The quick brown" "Once upon a time"

# With streaming for large datasets (much faster startup)
python spiking_transformer.py --training-mode single-gpu --max-steps 1000 --dataset-size 50000 --streaming --cache-size 2000

# Use standard snn.Leaky instead of conv1d implementation
python spiking_transformer.py --training-mode single-gpu --max-steps 1000 --leaky-implementation standard

# Spiking MLP
python mlp.py --training-mode single-gpu --epochs 3 --batch-size 32
```

### Multi-GPU Training with FSDP2
```bash
# Spiking Transformer
torchrun --nproc_per_node=2 spiking_transformer.py --training-mode fsdp2 --epochs 10 --batch-size 16

# Spiking MLP
torchrun --nproc_per_node=2 mlp.py --training-mode fsdp2 --epochs 10 --batch-size 32
```

### Multi-GPU Training with DDP
```bash
# Spiking Transformer
torchrun --nproc_per_node=2 spiking_transformer.py --training-mode ddp --epochs 10 --batch-size 16

# Spiking MLP
torchrun --nproc_per_node=2 mlp.py --training-mode ddp --epochs 10 --batch-size 32
```

## Key Parameters

### Spiking Transformer Parameters
- `--vocab-size`: Vocabulary size for language modeling (default: 10000)
- `--d-model`: Model dimension (default: 256)
- `--n-heads`: Number of attention heads (default: 8)
- `--n-layers`: Number of transformer layers (default: 4)
- `--seq-len`: Sequence length (default: 128)
- `--num-steps`: Time steps for spiking simulation (default: 25)
- `--beta`: Neuron decay rate (default: 0.9)
- `--leaky-implementation`: Leaky neuron implementation: `conv1d` (10-30x faster) or `standard` snn.Leaky (default: conv1d)

### General Training Parameters
- `--epochs`: Number of training epochs
- `--batch-size`: Batch size per GPU
- `--lr`: Learning rate
- `--mixed-precision`: Enable mixed precision training
- `--torch-compile`: Enable torch.compile optimization

### FSDP2 Advanced Features
- `--activation-checkpointing`: Save memory with activation checkpointing
- `--cpu-offload`: Offload parameters to CPU (saves GPU memory)
- `--hsdp`: Enable Hybrid Sharded Data Parallel for multi-node
- `--clip-grad-norm`: Gradient clipping norm

### Text Generation Parameters
- `--generate-frequency`: Generate text samples every N steps (default: 500, 0 to disable)
- `--generate-length`: Length of generated text samples (default: 50)
- `--generate-prompts`: Prompts for text generation (default: ["The", "In", "This"])
- `--temperature`: Temperature for text generation sampling (default: 1.0)

### Dataset Loading Parameters
- `--streaming`: Use streaming dataset loading (default: auto-enabled for dataset-size > 5000)
- `--no-streaming`: Force non-streaming dataset loading (loads all data upfront)
- `--cache-size`: Number of sequences to cache when streaming (default: 1000)

## Model Architecture Details

### Spiking Transformer
The spiking transformer implements:
- **Spiking Multi-Head Attention**: Attention mechanism with spiking neurons
- **Spiking Feed-Forward Networks**: Standard transformer FFN with spiking activations
- **Temporal Dynamics**: Multiple time steps simulate biological neural dynamics
- **Causal Masking**: Proper autoregressive language modeling
- **Residual Connections**: Skip connections around attention and FFN blocks

### Key Features
- **Time-based Processing**: Models process inputs across multiple time steps
- **Spike-based Communication**: Neurons communicate via discrete spikes
- **Biological Plausibility**: Incorporates membrane dynamics and reset mechanisms
- **Energy Efficiency**: Sparse spike patterns can reduce computational load

## Performance Notes

- Start with smaller models for testing (e.g., `--d-model 64 --n-layers 2`)
- The spiking transformer requires more memory than standard transformers due to temporal dimension
- Reduce `--num-steps` for faster training at the cost of temporal dynamics
- Use `--activation-checkpointing` to reduce memory usage
- FSDP2 is most beneficial for larger models that don't fit on a single GPU

## Visualization

Both scripts generate training plots by default:
- Training/validation loss curves
- Step-wise metrics
- Spike activity analysis (when enabled)

Use `--disable-plots` to skip plot generation.