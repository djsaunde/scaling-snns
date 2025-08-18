"""
Spiking Transformer Training with FSDP2

This script implements a spiking transformer model for language modeling pretraining.
Based on the MLP example but adapted for transformer architecture and text data.

Usage:
    torchrun --nproc_per_node=2 spiking_transformer.py
"""

import argparse
import math
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")

from datasets import load_dataset
import snntorch as snn
from snntorch import surrogate
from snntorch.distributed import setup_distributed
from snntorch.trainer import create_distributed_dataloader
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from transformers import GPT2Tokenizer

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from conv1d_leaky import LeakyConv1d


def parse_args():
    """Parse command line arguments for configurable training parameters."""
    parser = argparse.ArgumentParser(
        description="FSDP2 Spiking Transformer Training for Language Modeling"
    )

    # Model parameters
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
        help="Vocabulary size (default: 10000)",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=256,
        help="Model dimension (default: 256)",
    )
    parser.add_argument(
        "--n-heads",
        type=int,
        default=8,
        help="Number of attention heads (default: 8)",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=4,
        help="Number of transformer layers (default: 4)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=128,
        help="Sequence length (default: 128)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.9,
        help="Leaky neuron decay rate (default: 0.9)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=25,
        help="Number of time steps (default: 25)",
    )
    parser.add_argument(
        "--leaky-implementation",
        type=str,
        choices=["conv1d", "standard"],
        default="conv1d",
        help="Leaky neuron implementation: conv1d (10-30x faster) or standard snn.Leaky (default: conv1d)",
    )

    # Training parameters
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5000,
        help="Maximum number of training steps (default: 5000)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size per GPU (default: 16)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)"
    )

    # Training options
    parser.add_argument(
        "--training-mode",
        type=str,
        choices=["fsdp2", "ddp", "single-gpu"],
        default="fsdp2",
        help="Training mode: fsdp2, ddp, or single-gpu (default: fsdp2)",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed precision training",
    )
    parser.add_argument(
        "--clip-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm (default: 1.0)",
    )

    # FSDP2 Advanced Features
    parser.add_argument(
        "--activation-checkpointing",
        action="store_true",
        help="Enable activation checkpointing for memory savings",
    )
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Enable CPU offloading for FSDP2 (slower but saves GPU memory)",
    )
    parser.add_argument(
        "--hsdp",
        action="store_true",
        help="Enable Hybrid Sharded Data Parallel for multi-node training",
    )
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Enable torch.compile for model optimization (requires PyTorch 2.0+)",
    )

    # Dataset options
    parser.add_argument(
        "--dataset-type",
        type=str,
        choices=["synthetic", "wikitext"],
        default="wikitext",
        help="Dataset type: synthetic or wikitext (default: wikitext)",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=10000,
        help="Number of samples to subset the dataset to (default: 10000)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming dataset loading (default: True for dataset-size > 5000)",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Force non-streaming dataset loading (loads all data upfront)",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=1000,
        help="Number of sequences to cache when streaming (default: 1000)",
    )
    parser.add_argument(
        "--wikitext-subset",
        type=str,
        default="wikitext-103",
        help="WikiText subset to use: wikitext-2 or wikitext-103 (default: wikitext-103)",
    )
    parser.add_argument(
        "--min-text-length",
        type=int,
        default=50,
        help="Minimum text length for WikiText articles (default: 50)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation split ratio (default: 0.2)",
    )
    parser.add_argument(
        "--eval-frequency",
        type=int,
        default=100,
        help="Evaluate on validation set every N steps (default: 100)",
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=500,
        help="Maximum validation steps per evaluation (default: 500)",
    )

    # Output options
    parser.add_argument(
        "--plot-prefix",
        type=str,
        default="spiking_transformer",
        help="Prefix for output plot files (default: spiking_transformer)",
    )
    parser.add_argument(
        "--disable-plots",
        action="store_true",
        help="Disable generation of visualization plots",
    )

    # Generation options
    parser.add_argument(
        "--generate-frequency",
        type=int,
        default=0,
        help="Generate text samples every N steps (default: 500, 0 to disable)",
    )
    parser.add_argument(
        "--generate-length",
        type=int,
        default=50,
        help="Length of generated text samples (default: 50)",
    )
    parser.add_argument(
        "--generate-prompts",
        type=str,
        nargs="+",
        default=["The", "In", "This"],
        help="Prompts for text generation (default: ['The', 'In', 'This'])",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for text generation sampling (default: 1.0)",
    )

    return parser.parse_args()


class CausalMultiHeadAttention(nn.Module):
    """Standard Multi-Head Attention with causal masking (no spiking)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Linear projections for Q, K, V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # Linear projections
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Attention computation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply causal mask for language modeling
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        scores.masked_fill_(mask == 0, -1e9)

        # Softmax attention weights
        attn_weights = F.softmax(scores, dim=-1)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)

        # Reshape back
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        )

        # Final linear projection (no spiking)
        output = self.w_o(attn_output)

        return output


class SpikingTransformerBlock(nn.Module):
    """Single transformer block with spiking neurons only in FFN."""

    def __init__(self, d_model, n_heads, beta=0.9, leaky_implementation="conv1d"):
        super().__init__()

        # Standard attention (no spiking)
        self.attention = CausalMultiHeadAttention(d_model, n_heads)

        # Feed-forward network with spiking nonlinearity
        self.ff1 = nn.Linear(d_model, 4 * d_model)
        
        # Choose leaky implementation based on argument
        if leaky_implementation == "conv1d":
            self.ff1_spike = LeakyConv1d(
                beta=beta,
                spike_grad=surrogate.fast_sigmoid(),
                reset_mechanism="zero",
            )
        else:  # standard
            self.ff1_spike = snn.Leaky(
                beta=beta,
                spike_grad=surrogate.fast_sigmoid(),
                reset_mechanism="zero",
            )
        
        self.ff2 = nn.Linear(4 * d_model, d_model)

        # Layer normalization (applied before layers)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention with residual connection (no spiking)
        x_norm = self.ln1(x)
        attn_out = self.attention(x_norm)
        x = x + attn_out

        # Feed-forward with spiking nonlinearity
        x_norm = self.ln2(x)
        ff_out = self.ff1(x_norm)
        ff_spikes, ff_mem = self.ff1_spike(ff_out)  # Replace GELU/ReLU with spiking
        ff_out2 = self.ff2(ff_spikes)
        x = x + ff_out2

        return x, ff_mem


class SpikingTransformer(nn.Module):
    """Spiking Transformer model for language modeling."""

    def __init__(
        self,
        vocab_size=10000,
        d_model=256,
        n_heads=8,
        n_layers=4,
        seq_len=128,
        beta=0.9,
        num_steps=25,
        leaky_implementation="conv1d",
    ):
        super().__init__()

        self.d_model = d_model
        self.num_steps = num_steps
        self.seq_len = seq_len

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(seq_len, d_model))

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [SpikingTransformerBlock(d_model, n_heads, beta, leaky_implementation) for _ in range(n_layers)]
        )

        # Output projection (no spiking - standard language modeling head)
        self.output_projection = nn.Linear(d_model, vocab_size)

        # Layer normalization
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Forward pass for a single time step.
        Args:
            x: Token IDs of shape (batch_size, seq_len)
        Returns:
            logits: Output logits for language modeling
        """
        batch_size, seq_len = x.shape

        # Token embeddings
        token_emb = self.token_embedding(x)  # (batch, seq_len, d_model)

        # Add positional embeddings
        pos_emb = self.pos_embedding[:seq_len, :].unsqueeze(0)
        x = token_emb + pos_emb

        # Pass through transformer blocks
        for block in self.blocks:
            x, _ = block(x)

        # Final layer norm
        x = self.ln_f(x)

        # Output projection (standard language modeling)
        logits = self.output_projection(x)

        return logits


class GPT2TokenizerWrapper:
    """Wrapper for GPT-2 tokenizer to match interface."""

    def __init__(self, vocab_size=None):
        # Use GPT-2 tokenizer (50257 tokens)
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

        # Add padding token (GPT-2 doesn't have one by default)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.vocab_size = len(self.tokenizer)
        self.vocab_built = True

        # Special token IDs
        self.pad_id = self.tokenizer.pad_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.bos_id = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.eos_id
        )

        print(f"Using GPT-2 tokenizer with {self.vocab_size} tokens")

    def build_vocab(self, texts):
        """GPT-2 tokenizer already has vocabulary built."""
        pass

    def encode(self, text):
        """Convert text to token IDs."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids):
        """Convert token IDs back to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


class StreamingWikiTextDataset(Dataset):
    """Streaming WikiText dataset for language modeling."""

    def __init__(
        self,
        seq_len=128,
        dataset_size=10000,
        num_steps=25,
        val_split=0.0,
        use_val=False,
        wikitext_subset="wikitext-2",
        min_text_length=100,
        vocab_size=10000,
        cache_size=1000,  # Number of sequences to cache
    ):
        self.seq_len = seq_len
        self.num_steps = num_steps
        self.vocab_size = vocab_size
        self.min_text_length = min_text_length
        self.cache_size = cache_size
        self.use_val = use_val
        self.val_split = val_split
        
        # Setup tokenizer
        print("Initializing GPT-2 tokenizer...")
        self.tokenizer = GPT2TokenizerWrapper()
        self.vocab_size = self.tokenizer.vocab_size
        print(f"Using GPT-2 vocabulary size: {self.vocab_size}")

        # Load WikiText dataset (streaming)
        print(f"Setting up streaming WikiText dataset: {wikitext_subset}")
        if wikitext_subset == "wikitext-103":
            self.wiki_dataset = load_dataset(
                "Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True
            )
        else:
            self.wiki_dataset = load_dataset(
                "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", streaming=True
            )
        
        # Create iterator and cache
        self.dataset_iter = iter(self.wiki_dataset)
        self.sequence_cache = []
        self.cache_index = 0
        
        # Estimate dataset size based on dataset_size parameter
        self.estimated_size = dataset_size
        
        # Pre-populate cache
        print("Pre-populating sequence cache...")
        self._populate_cache()
        
        # Handle train/validation split
        if val_split > 0:
            # For streaming, we approximate the split
            self.train_size = int(self.estimated_size * (1 - val_split))
            self.val_size = self.estimated_size - self.train_size
            
            if use_val:
                # Skip training portion for validation
                self.start_index = self.train_size
                self.dataset_length = self.val_size
            else:
                # Use training portion
                self.start_index = 0
                self.dataset_length = self.train_size
        else:
            self.start_index = 0
            self.dataset_length = self.estimated_size
        
        print(f"Dataset ready - estimated {self.dataset_length} sequences")
    
    def _populate_cache(self):
        """Populate the sequence cache with tokenized sequences."""
        target_cache_size = min(self.cache_size, self.estimated_size)
        
        while len(self.sequence_cache) < target_cache_size:
            try:
                article = next(self.dataset_iter)
                text = article["text"].strip()
                
                # Skip empty lines and headers
                if len(text) >= self.min_text_length and not text.startswith("=") and text:
                    token_ids = self.tokenizer.encode(text)
                    
                    # Split long articles into multiple sequences
                    for i in range(0, len(token_ids) - self.seq_len + 1, self.seq_len // 2):
                        sequence = token_ids[i : i + self.seq_len]
                        if len(sequence) == self.seq_len:
                            self.sequence_cache.append(torch.tensor(sequence, dtype=torch.long))
                            
                            if len(self.sequence_cache) >= target_cache_size:
                                break
                                
            except StopIteration:
                print("Reached end of dataset while populating cache")
                break
        
        print(f"Cached {len(self.sequence_cache)} sequences")
    
    def _refill_cache_if_needed(self):
        """Refill cache if we're running low on sequences."""
        if self.cache_index >= len(self.sequence_cache) - 100:  # Refill when 100 left
            print("Refilling sequence cache...")
            
            # Keep the last 100 sequences to avoid gaps
            self.sequence_cache = self.sequence_cache[-100:]
            self.cache_index = 0
            
            # Add new sequences
            while len(self.sequence_cache) < self.cache_size:
                try:
                    article = next(self.dataset_iter)
                    text = article["text"].strip()
                    
                    if len(text) >= self.min_text_length and not text.startswith("=") and text:
                        token_ids = self.tokenizer.encode(text)
                        
                        for i in range(0, len(token_ids) - self.seq_len + 1, self.seq_len // 2):
                            sequence = token_ids[i : i + self.seq_len]
                            if len(sequence) == self.seq_len:
                                self.sequence_cache.append(torch.tensor(sequence, dtype=torch.long))
                                
                                if len(self.sequence_cache) >= self.cache_size:
                                    break
                                    
                except StopIteration:
                    print("Reached end of dataset during cache refill")
                    break
            
            print(f"Cache refilled - now {len(self.sequence_cache)} sequences")

    def __len__(self):
        return self.dataset_length

    def __getitem__(self, idx):
        """
        Returns input and target sequences for language modeling.
        Input: tokens [0, 1, 2, ..., seq_len-2]
        Target: tokens [1, 2, 3, ..., seq_len-1]
        """
        # Adjust index based on train/val split
        actual_idx = (self.start_index + idx) % len(self.sequence_cache)
        
        # Refill cache if needed
        if actual_idx >= len(self.sequence_cache) - 50:
            self._refill_cache_if_needed()
            actual_idx = min(actual_idx, len(self.sequence_cache) - 1)
        
        sequence = self.sequence_cache[actual_idx]

        # For language modeling: predict next token
        input_seq = sequence[:-1]  # All tokens except last
        target_seq = sequence[1:]  # All tokens except first

        return input_seq, target_seq


class WikiTextDataset(Dataset):
    """Non-streaming WikiText dataset (loads all data upfront)."""

    def __init__(
        self,
        seq_len=128,
        dataset_size=10000,
        num_steps=25,
        val_split=0.0,
        use_val=False,
        wikitext_subset="wikitext-2",
        min_text_length=100,
        vocab_size=10000,
        cache_size=None,  # Ignored for non-streaming
    ):
        self.seq_len = seq_len
        self.num_steps = num_steps
        self.vocab_size = vocab_size

        # Setup tokenizer
        print("Initializing GPT-2 tokenizer...")
        self.tokenizer = GPT2TokenizerWrapper()
        self.vocab_size = self.tokenizer.vocab_size
        print(f"Using GPT-2 vocabulary size: {self.vocab_size}")

        # Load WikiText dataset (non-streaming)
        print(f"Loading WikiText dataset: {wikitext_subset}")
        if wikitext_subset == "wikitext-103":
            wiki_dataset = load_dataset(
                "Salesforce/wikitext", "wikitext-103-raw-v1", split="train"
            )
        else:
            wiki_dataset = load_dataset(
                "Salesforce/wikitext", "wikitext-2-raw-v1", split="train"
            )

        # Filter and process articles
        print("Processing WikiText articles...")
        articles = []
        processed_count = 0

        for article in tqdm(wiki_dataset, desc="Processing articles"):
            text = article["text"].strip()
            # Skip empty lines and headers
            if len(text) >= min_text_length and not text.startswith("=") and text:
                articles.append(text)
                processed_count += 1
                if processed_count >= dataset_size:
                    break

        print(f"Processed {len(articles)} articles")

        if len(articles) == 0:
            raise ValueError("No articles found meeting the minimum length requirement")

        # Tokenize all articles and create sequences
        print("Tokenizing articles...")
        self.sequences = []

        for article in tqdm(articles, desc="Tokenizing"):
            token_ids = self.tokenizer.encode(article)

            # Split long articles into multiple sequences
            for i in range(0, len(token_ids) - seq_len + 1, seq_len // 2):
                sequence = token_ids[i : i + seq_len]
                if len(sequence) == seq_len:
                    self.sequences.append(torch.tensor(sequence, dtype=torch.long))

        print(f"Created {len(self.sequences)} sequences")

        # Handle train/validation split
        if val_split > 0:
            total_sequences = len(self.sequences)
            val_size = int(total_sequences * val_split)
            train_size = total_sequences - val_size

            # Shuffle sequences for better split
            torch.manual_seed(42)
            indices = torch.randperm(total_sequences)

            if use_val:
                val_indices = indices[train_size:]
                self.sequences = [self.sequences[i] for i in val_indices]
            else:
                train_indices = indices[:train_size]
                self.sequences = [self.sequences[i] for i in train_indices]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        Returns input and target sequences for language modeling.
        Input: tokens [0, 1, 2, ..., seq_len-2]
        Target: tokens [1, 2, 3, ..., seq_len-1]
        """
        sequence = self.sequences[idx]

        # For language modeling: predict next token
        input_seq = sequence[:-1]  # All tokens except last
        target_seq = sequence[1:]  # All tokens except first

        return input_seq, target_seq


def create_simple_spiking_transformer(args):
    """Create a spiking transformer model."""
    # If using GPT-2 tokenizer, use its vocabulary size
    vocab_size = args.vocab_size

    # GPT-2 has 50257 tokens
    vocab_size = 50257
    print(f"Using GPT-2 vocabulary size: {vocab_size}")

    # For FSDP, try to create model on meta device to avoid memory allocation
    if args.training_mode == "fsdp2":
        print("Creating model on meta device for FSDP zero-memory initialization...")
        # with torch.device("meta"):
        model = SpikingTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            seq_len=args.seq_len - 1,  # -1 because we use seq_len-1 for input
            beta=args.beta,
            num_steps=args.num_steps,
            leaky_implementation=args.leaky_implementation,
        )
    else:
        # For single-GPU and DDP, create normally
        model = SpikingTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            seq_len=args.seq_len - 1,  # -1 because we use seq_len-1 for input
            beta=args.beta,
            num_steps=args.num_steps,
            leaky_implementation=args.leaky_implementation,
        )

    # Add activation checkpointing attribute
    if hasattr(args, "activation_checkpointing"):
        model.activation_checkpointing = args.activation_checkpointing

    return model


def create_text_data(args, use_val=False):
    """Create text dataset based on dataset type."""
    # Determine whether to use streaming
    use_streaming = args.streaming or (args.dataset_size > 5000 and not args.no_streaming)
    
    if use_streaming:
        print(f"Using streaming dataset (cache_size={args.cache_size})")
        return StreamingWikiTextDataset(
            seq_len=args.seq_len,
            dataset_size=args.dataset_size,
            num_steps=args.num_steps,
            val_split=args.val_split,
            use_val=use_val,
            wikitext_subset=args.wikitext_subset,
            min_text_length=args.min_text_length,
            vocab_size=args.vocab_size,
            cache_size=args.cache_size,
        )
    else:
        print("Using non-streaming dataset (loads all data upfront)")
        return WikiTextDataset(
            seq_len=args.seq_len,
            dataset_size=args.dataset_size,
            num_steps=args.num_steps,
            val_split=args.val_split,
            use_val=use_val,
            wikitext_subset=args.wikitext_subset,
            min_text_length=args.min_text_length,
            vocab_size=args.vocab_size,
            cache_size=args.cache_size,
        )


def setup_training_mode(args):
    """
    Setup training mode: FSDP2, DDP, or single-GPU.

    Returns:
        tuple: (device, is_distributed, local_rank)
    """
    if args.training_mode == "single-gpu":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return device, False, 0

    elif args.training_mode == "ddp":
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        return device, True, local_rank

    else:  # fsdp2
        local_rank = setup_distributed()
        device = torch.device(f"cuda:{local_rank}")
        return device, True, local_rank


def setup_model_for_training(model, args, device):
    """
    Setup model based on training mode.

    Returns:
        model: Wrapped model ready for training
    """
    if args.training_mode == "single-gpu":
        return model.to(device)

    elif args.training_mode == "ddp":
        model = model.to(device)
        return DDP(model, device_ids=[device.index])
    else:  # fsdp2
        # Keep model on CPU - FSDP will handle device placement
        # This is crucial for memory efficiency!
        
        # Set up auto wrap policy for FSDP (much lower threshold for better sharding)
        def auto_wrap_policy(module, recurse, nonwrapped_numel):
            return size_based_auto_wrap_policy(
                module, recurse, nonwrapped_numel, min_num_params=int(1e4)  # 10K params minimum
            )

        # Set up mixed precision if requested
        mixed_precision_policy = None
        if getattr(args, "mixed_precision", False):
            mixed_precision_policy = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )

        # Set up sharding strategy
        sharding_strategy = ShardingStrategy.FULL_SHARD
        if getattr(args, "hsdp", False):
            sharding_strategy = ShardingStrategy.HYBRID_SHARD

        # Set up CPU offloading for memory efficiency
        cpu_offload = None
        if getattr(args, "cpu_offload", False):
            cpu_offload = CPUOffload(offload_params=True)

        # For meta device models, we need to use param_init_fn to properly initialize
        def param_init_fn(module):
            """Initialize parameters properly after FSDP wrapping."""
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
            elif hasattr(module, 'weight') and module.weight is not None:
                # Standard initialization for linear layers
                if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
                # For embeddings
                elif len(module.weight.shape) == 2:
                    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Check if model is on meta device by looking at first parameter
        is_meta_device = False
        try:
            first_param = next(model.parameters())
            is_meta_device = first_param.device.type == 'meta'
        except StopIteration:
            # Model has no parameters
            is_meta_device = False
        
        # Wrap model with FSDP 
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision_policy,
            sharding_strategy=sharding_strategy,
            device_id=device,
            cpu_offload=cpu_offload,
            param_init_fn=param_init_fn if is_meta_device else None,
        )

        return model


def create_dataloader_for_mode(dataset, args, is_distributed):
    """Create appropriate dataloader based on training mode."""
    if is_distributed:
        return create_distributed_dataloader(dataset, batch_size=args.batch_size)
    else:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )


def evaluate_model(
    model,
    val_dataloader,
    loss_fn,
    num_steps,
    device,
    is_distributed=False,
    max_val_steps=None,
):
    """
    Evaluate model on validation set.

    Returns:
        dict: Validation metrics
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0

    with torch.no_grad():
        should_print = not is_distributed or dist.get_rank() == 0

        # Create iterator with optional step limiting
        if max_val_steps is not None:
            val_iter = iter(val_dataloader)
            val_range = range(min(max_val_steps, len(val_dataloader)))
            if should_print:
                val_pbar = tqdm(
                    val_range,
                    desc=f"Validation (max {max_val_steps} steps)",
                    leave=False,
                )
            else:
                val_pbar = val_range
        else:
            if should_print:
                val_pbar = tqdm(val_dataloader, desc="Validation", leave=False)
            else:
                val_pbar = val_dataloader
            val_iter = None

        for batch_idx, batch_data in enumerate(val_pbar):
            # Handle step limiting
            if max_val_steps is not None:
                if batch_idx >= max_val_steps:
                    break
                try:
                    input_seq, target_seq = next(val_iter)
                except StopIteration:
                    break
            else:
                input_seq, target_seq = batch_data
            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)

            # Reset model state
            def reset_states(module):
                if hasattr(module, "reset_mem"):
                    module.reset_mem()

            model.apply(reset_states)

            # Forward pass through time steps (average spiking activations)
            accumulated_logits = None
            for step in range(num_steps):
                logits = model(input_seq)  # Now returns logits directly

                if accumulated_logits is None:
                    accumulated_logits = logits
                else:
                    accumulated_logits = accumulated_logits + logits

            # Average the accumulated logits across time steps
            accumulated_logits = accumulated_logits / num_steps

            # Reshape for loss computation: (batch * seq_len, vocab_size)
            batch_size, seq_len, vocab_size = accumulated_logits.shape
            logits_flat = accumulated_logits.view(-1, vocab_size)
            target_seq_flat = target_seq.view(-1)

            val_loss = loss_fn(logits_flat, target_seq_flat).item()
            total_loss += val_loss
            num_batches += 1

            # Calculate accuracy
            predicted = torch.argmax(logits_flat, dim=1)
            correct = (predicted == target_seq_flat).sum().item()
            batch_accuracy = correct / target_seq_flat.size(0)

            total_correct += correct
            total_samples += target_seq_flat.size(0)

            if should_print and hasattr(val_pbar, "set_postfix"):
                val_pbar.set_postfix(
                    {"Loss": f"{val_loss:.4f}", "Acc": f"{batch_accuracy:.4f}"}
                )

    # Aggregate across distributed processes if needed
    if is_distributed and dist.is_initialized():
        metrics_tensor = torch.tensor(
            [total_loss, total_correct, total_samples, num_batches],
            dtype=torch.float32,
            device=device,
        )
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
        total_loss, total_correct, total_samples, num_batches = metrics_tensor.tolist()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "total_samples": int(total_samples),
    }


def generate_text(
    model,
    tokenizer,
    prompts,
    max_length=50,
    temperature=1.0,
    num_steps=25,
    device="cuda",
):
    """
    Generate text samples using the spiking transformer.

    Args:
        model: Trained spiking transformer model
        tokenizer: Tokenizer (GPT2TokenizerWrapper or SimpleTokenizer)
        prompts: List of prompt strings
        max_length: Maximum length to generate
        temperature: Sampling temperature
        num_steps: Number of spiking time steps
        device: Device to run on

    Returns:
        List of generated text samples
    """
    model.eval()
    generated_samples = []

    with torch.no_grad():
        for prompt in prompts:
            # Encode prompt
            if hasattr(tokenizer, "tokenizer"):  # GPT2TokenizerWrapper
                prompt_tokens = tokenizer.encode(prompt)
            else:  # SimpleTokenizer
                prompt_tokens = tokenizer.encode(prompt)

            if len(prompt_tokens) == 0:
                prompt_tokens = (
                    [tokenizer.bos_id] if hasattr(tokenizer, "bos_id") else [1]
                )

            # Convert to tensor
            generated = torch.tensor(
                prompt_tokens, dtype=torch.long, device=device
            ).unsqueeze(0)

            # Generate tokens one by one
            for _ in range(max_length):
                # Reset model state for each token generation
                def reset_states(module):
                    if hasattr(module, "reset_mem"):
                        module.reset_mem()

                model.apply(reset_states)

                # Get input sequence (use last seq_len tokens)
                seq_len = model.seq_len
                if generated.size(1) > seq_len:
                    input_seq = generated[:, -seq_len:]
                else:
                    # Pad if too short
                    pad_length = seq_len - generated.size(1)
                    if hasattr(tokenizer, "pad_id"):
                        pad_id = tokenizer.pad_id
                    else:
                        pad_id = 0
                    padding = torch.full(
                        (1, pad_length), pad_id, dtype=torch.long, device=device
                    )
                    input_seq = torch.cat([padding, generated], dim=1)

                # Forward pass through time steps
                accumulated_logits = None
                for step in range(num_steps):
                    logits = model(input_seq)
                    if accumulated_logits is None:
                        accumulated_logits = logits
                    else:
                        accumulated_logits = accumulated_logits + logits

                # Average across time steps
                accumulated_logits = accumulated_logits / num_steps

                # Get logits for the last position (next token prediction)
                next_token_logits = accumulated_logits[0, -1, :] / temperature

                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)

                # Add to sequence
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)

                # Stop if we hit EOS token
                if (
                    hasattr(tokenizer, "eos_id")
                    and next_token.item() == tokenizer.eos_id
                ):
                    break

            # Decode generated sequence
            generated_tokens = generated[0].cpu().tolist()
            if hasattr(tokenizer, "tokenizer"):  # GPT2TokenizerWrapper
                generated_text = tokenizer.decode(generated_tokens)
            else:  # SimpleTokenizer
                generated_text = tokenizer.decode(generated_tokens)

            generated_samples.append(
                {
                    "prompt": prompt,
                    "generated_text": generated_text,
                    "tokens": generated_tokens,
                    "length": len(generated_tokens),
                }
            )

    return generated_samples


def manual_train_step(
    model, input_seq, target_seq, optimizer, loss_fn, num_steps, device
):
    """
    Manual training step for language modeling.

    Returns:
        dict: Training statistics
    """
    model.train()
    optimizer.zero_grad()

    # Reset model state
    def reset_states(module):
        if hasattr(module, "reset_mem"):
            module.reset_mem()

    model.apply(reset_states)

    # Forward pass through time steps (average logits from spiking FFN)
    logits_recordings = []
    accumulated_logits = None

    for step in range(num_steps):
        logits = model(input_seq)  # Now returns logits directly
        logits_recordings.append(logits.detach().clone())

        if accumulated_logits is None:
            accumulated_logits = logits
        else:
            accumulated_logits = accumulated_logits + logits

    # Average the accumulated logits across time steps
    accumulated_logits = accumulated_logits / num_steps

    # Reshape for loss computation
    batch_size, seq_len, vocab_size = accumulated_logits.shape
    logits_flat = accumulated_logits.view(-1, vocab_size)
    target_seq_flat = target_seq.view(-1)

    # Compute loss
    loss = loss_fn(logits_flat, target_seq_flat)

    # Backward pass
    loss.backward()
    optimizer.step()

    return {
        "loss": loss.item(),
        "logits_recordings": logits_recordings,
        "predictions": logits_flat,
        "targets": target_seq_flat,
    }


def main():
    """Main function for spiking transformer training."""

    args = parse_args()

    # Setup training mode
    device, is_distributed, local_rank = setup_training_mode(args)

    should_print = (not is_distributed) or (dist.get_rank() == 0)

    if should_print:
        print(f"Starting {args.training_mode.upper()} Spiking Transformer training:")
        print(
            f"  Model: vocab={args.vocab_size}, d_model={args.d_model}, heads={args.n_heads}, layers={args.n_layers}"
        )
        print(f"  Sequence length: {args.seq_len}, Time steps: {args.num_steps}")
        print(
            f"  Max steps: {args.max_steps}, Batch size: {args.batch_size}, LR: {args.lr}"
        )
        print(
            f"  Training mode: {args.training_mode}, Mixed precision: {args.mixed_precision}"
        )

    # Create model
    model = create_simple_spiking_transformer(args)
    model = setup_model_for_training(model, args, device)

    if args.torch_compile:
        model = torch.compile(model)

    if should_print:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model has {total_params:,} parameters")

    # Create datasets
    if should_print:
        print("Creating text datasets...")

    train_dataset = create_text_data(args, use_val=False)
    train_dataloader = create_dataloader_for_mode(train_dataset, args, is_distributed)

    val_dataset = create_text_data(args, use_val=True)
    val_dataloader = create_dataloader_for_mode(val_dataset, args, is_distributed)

    if should_print:
        print(
            f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}"
        )

    # Setup training components
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    # Training loop (step-based)
    step_losses = []
    step_accuracies = []
    val_losses = []
    val_accuracies = []
    val_steps = []

    # Create infinite dataloader iterator
    def infinite_dataloader(dataloader):
        epoch = 0
        while True:
            if is_distributed and hasattr(dataloader.sampler, "set_epoch"):
                dataloader.sampler.set_epoch(epoch)
            for batch in dataloader:
                yield batch
            epoch += 1

    train_iter = infinite_dataloader(train_dataloader)

    if should_print:
        pbar = tqdm(range(args.max_steps), desc="Training", leave=True)
    else:
        pbar = range(args.max_steps)

    for step in pbar:
        step_start_time = time.time()

        # Get next batch
        input_seq, target_seq = next(train_iter)
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)

        # Manual training step
        step_stats = manual_train_step(
            model, input_seq, target_seq, optimizer, loss_fn, args.num_steps, device
        )

        step_loss = step_stats["loss"]

        # Calculate accuracy
        with torch.no_grad():
            predicted = torch.argmax(step_stats["predictions"], dim=1)
            correct = (predicted == step_stats["targets"]).sum().item()
            step_accuracy = correct / step_stats["targets"].size(0)

        # Store metrics
        if should_print:
            step_losses.append(step_loss)
            step_accuracies.append(step_accuracy)

        step_time = time.time() - step_start_time

        # Update progress bar
        if should_print and hasattr(pbar, "set_postfix"):
            pbar.set_postfix(
                {
                    "Loss": f"{step_loss:.4f}",
                    "Acc": f"{step_accuracy:.4f}",
                    "Time": f"{step_time:.3f}s",
                    "Step": f"{step+1}/{args.max_steps}",
                }
            )

        # Validation
        if (step + 1) % args.eval_frequency == 0:
            if should_print:
                print(f"\nStep {step + 1}: Evaluating on validation set...")

            val_stats = evaluate_model(
                model,
                val_dataloader,
                loss_fn,
                args.num_steps,
                device,
                is_distributed,
                args.max_val_steps,
            )

            val_losses.append(val_stats["loss"])
            val_accuracies.append(val_stats["accuracy"])
            val_steps.append(step + 1)

            if should_print:
                print(
                    f"Step {step + 1}: Validation - Loss: {val_stats['loss']:.4f}, Accuracy: {val_stats['accuracy']:.4f}"
                )
                print()  # Empty line for readability

        # Text generation
        if args.generate_frequency > 0 and (step + 1) % args.generate_frequency == 0:
            if should_print:
                print(f"\nStep {step + 1}: Generating text samples...")

                # Get tokenizer from dataset
                tokenizer = train_dataset.tokenizer

                # Generate samples
                samples = generate_text(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=args.generate_prompts,
                    max_length=args.generate_length,
                    temperature=args.temperature,
                    num_steps=args.num_steps,
                    device=device,
                )

                # Print generated samples
                for i, sample in enumerate(samples):
                    print(f"  Prompt {i+1}: '{sample['prompt']}'")
                    print(f"  Generated: '{sample['generated_text']}'")
                    print(f"  Length: {sample['length']} tokens")
                    print()

                print()  # Empty line for readability

    if should_print:
        print("\nTraining completed successfully!")

        if not args.disable_plots:
            # Create step-wise training metrics plots
            if step_losses and step_accuracies:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

                # Training loss over steps
                ax1.plot(
                    range(1, len(step_losses) + 1),
                    step_losses,
                    "b-",
                    linewidth=1,
                    alpha=0.7,
                )
                ax1.set_title("Training Loss Over Steps", fontsize=16)
                ax1.set_xlabel("Training Step", fontsize=14)
                ax1.set_ylabel("Loss", fontsize=14)
                ax1.grid(True, alpha=0.3)

                # Training accuracy over steps
                ax2.plot(
                    range(1, len(step_accuracies) + 1),
                    step_accuracies,
                    "g-",
                    linewidth=1,
                    alpha=0.7,
                )
                ax2.set_title("Training Accuracy Over Steps", fontsize=16)
                ax2.set_xlabel("Training Step", fontsize=14)
                ax2.set_ylabel("Accuracy", fontsize=14)
                ax2.set_ylim(0, 1)
                ax2.grid(True, alpha=0.3)

                plt.tight_layout()
                training_metrics_name = f"{args.plot_prefix}_training_metrics.png"
                plt.savefig(training_metrics_name, dpi=300, bbox_inches="tight")
                print(f"Training metrics plot saved as '{training_metrics_name}'")
                plt.close()

            # Create validation metrics plot
            if val_losses and val_accuracies:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

                # Validation loss
                ax1.plot(
                    val_steps,
                    val_losses,
                    "r-",
                    linewidth=2,
                    marker="o",
                    label="Validation Loss",
                )
                ax1.set_title("Validation Loss Over Steps", fontsize=16)
                ax1.set_xlabel("Training Step", fontsize=14)
                ax1.set_ylabel("Loss", fontsize=14)
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Validation accuracy
                ax2.plot(
                    val_steps,
                    val_accuracies,
                    "g-",
                    linewidth=2,
                    marker="s",
                    label="Validation Accuracy",
                )
                ax2.set_title("Validation Accuracy Over Steps", fontsize=16)
                ax2.set_xlabel("Training Step", fontsize=14)
                ax2.set_ylabel("Accuracy", fontsize=14)
                ax2.set_ylim(0, 1)
                ax2.legend()
                ax2.grid(True, alpha=0.3)

                plt.tight_layout()
                val_metrics_name = f"{args.plot_prefix}_validation_metrics.png"
                plt.savefig(val_metrics_name, dpi=300, bbox_inches="tight")
                print(f"Validation metrics plot saved as '{val_metrics_name}'")
                plt.close()

    # Cleanup
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
