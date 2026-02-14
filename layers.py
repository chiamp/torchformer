import os
import time

import math

import torch
from torch import nn

from config import Config


def get_positional_encoding(sequence_length: int, num_embedding_features: int) -> torch.Tensor:
  position_vector = torch.arange(sequence_length).float()  # (sequence,)
  embedding_feature_vector = (torch.arange(num_embedding_features) // 2) * 2  # vector [0, 0, 2, 2, 4, 4, ...], of shape (d_model,)
  positional_embeddings = torch.einsum(
    'p,d->pd',
    position_vector,
    1 / (10000**(embedding_feature_vector/num_embedding_features))
  ).float()  # outer product, shape (sequence, d_model)

  positional_embeddings[:,::2] = torch.sin(positional_embeddings[:,::2])
  positional_embeddings[:,1::2] = torch.cos(positional_embeddings[:,1::2])

  return positional_embeddings  # (sequence, d_model)


def get_2d_causal_mask(sequence_length: int) -> torch.Tensor:
  # Upper triangle mask (NOTE: the diagonal is not masked).
  mask = torch.ones((sequence_length, sequence_length))
  # Convert binary array to boolean array; True indicates we want to mask it
  return torch.triu(mask, diagonal=1) == 1  # (sequence_q, sequence_k)


class EncoderSublayer(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.relu = nn.ReLU()
    self.attention_layer = nn.MultiheadAttention(config.num_embedding_features, config.num_heads, batch_first=True)
    self.attention_layernorm = nn.LayerNorm(config.num_embedding_features)
    self.dense_in_layer = nn.Linear(config.num_embedding_features, config.num_inner_dense_features)
    self.dense_out_layer = nn.Linear(config.num_inner_dense_features, config.num_embedding_features)
    self.dense_layernorm = nn.LayerNorm(config.num_embedding_features)

  def forward(self, x: torch.Tensor, *, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence, d_model)
    # All intermediate outputs are the same shape.
    # Use the same input x to compute query, key and value projections
    attention_out, _ = self.attention_layer(x, x, x, key_padding_mask=padding_mask, need_weights=False)
    x = self.attention_layernorm(attention_out + x)
    dense_out = self.dense_out_layer(self.relu(self.dense_in_layer(x)))
    return self.dense_layernorm(dense_out + x)

class Encoder(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    vocab_size = config.task.vocab_size

    self.positional_encoding: torch.Tensor
    positional_encoding = get_positional_encoding(
      sequence_length=config.task.max_sequence_length,
      num_embedding_features=self.config.num_embedding_features
    )[None, :, :]  # (1, sequence, d_model)
    self.register_buffer('positional_encoding', positional_encoding)

    self.embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.num_embedding_features)
    self.encoder_sublayers = nn.ModuleList([EncoderSublayer(config) for _ in range(config.num_encoder_layers)])

  def forward(self, x: torch.Tensor, *, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence)
    x = self.embedding_layer(x) * math.sqrt(self.config.num_embedding_features)  # (batch, sequence, d_model)
    x += self.positional_encoding  # broadcast over batch dimension

    for encoder_sublayer in self.encoder_sublayers:
      x = encoder_sublayer(x, padding_mask=padding_mask)
    return x


class DecoderSublayer(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.relu = nn.ReLU()
    self.masked_attention_layer = nn.MultiheadAttention(config.num_embedding_features, config.num_heads, batch_first=True)
    self.masked_attention_layernorm = nn.LayerNorm(config.num_embedding_features)
    self.cross_attention_layer = nn.MultiheadAttention(config.num_embedding_features, config.num_heads, batch_first=True)
    self.cross_attention_layernorm = nn.LayerNorm(config.num_embedding_features)
    self.dense_in_layer = nn.Linear(config.num_embedding_features, config.num_inner_dense_features)
    self.dense_out_layer = nn.Linear(config.num_inner_dense_features, config.num_embedding_features)
    self.dense_layernorm = nn.LayerNorm(config.num_embedding_features)

  def forward(self, x: torch.Tensor, *, encoder_output: torch.Tensor, causal_mask: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence-1, d_model)
    # All intermediate outputs are the same shape.
    # Use the same input x to compute query, key and value projections
    attention_out, _ = self.masked_attention_layer(x, x, x, attn_mask=causal_mask, need_weights=False)
    x = self.masked_attention_layernorm(attention_out + x)
    attention_out, _ = self.cross_attention_layer(x, encoder_output, encoder_output, key_padding_mask=padding_mask, need_weights=False)
    x = self.cross_attention_layernorm(attention_out + x)
    dense_out = self.dense_out_layer(self.relu(self.dense_in_layer(x)))
    return self.dense_layernorm(dense_out + x)

class Decoder(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    vocab_size = config.task.vocab_size

    self.positional_encoding: torch.Tensor
    positional_encoding = get_positional_encoding(
      sequence_length=config.task.max_sequence_length-1,  # we don't decode the last token
      num_embedding_features=self.config.num_embedding_features
    )[None, :, :]  # (1, sequence-1, d_model)
    self.register_buffer('positional_encoding', positional_encoding)

    self.embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.num_embedding_features)
    self.decoder_sublayers = nn.ModuleList([DecoderSublayer(config) for _ in range(config.num_decoder_layers)])

    self.final_bias = nn.Parameter(torch.zeros(vocab_size))

  def forward(self, x: torch.Tensor, *, encoder_output: torch.Tensor, causal_mask: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence-1)
    x = self.embedding_layer(x) * math.sqrt(self.config.num_embedding_features)  # (batch, sequence-1, d_model)
    x += self.positional_encoding  # broadcast over batch dimension

    for decoder_sublayer in self.decoder_sublayers:
      x = decoder_sublayer(x, encoder_output=encoder_output, causal_mask=causal_mask, padding_mask=padding_mask)

    # Project back to vocab space
    x = x @ self.embedding_layer.weight.T  # (batch, sequence-1, d_model) @ (d_model, vocab)
    x += self.final_bias

    # Return raw logits, you can softmax outside of this function, if needed
    return x  # (batch, sequence-1, vocab)


class EncoderDecoder(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.name = str(time.time()).replace(".", "_")

    self.encoder = Encoder(config)
    self.decoder = Decoder(config)

  # teacher forcing
  def forward(self, encoder_input: torch.Tensor, decoder_input: torch.Tensor, *, causal_mask: torch.Tensor, padding_mask: torch.Tensor):
    # x is of shape (batch, sequence)
    # decoder_input is of shape (batch, sequence-1), since we don't predict the last token
    # causal_mask is of shape (sequence_q, sequence_k)
    # padding mask is of shape (batch, sequence)
    encoder_output = self.encoder(encoder_input, padding_mask=padding_mask)
    return self.decoder(decoder_input, encoder_output=encoder_output, causal_mask=causal_mask, padding_mask=padding_mask)  # (batch, sequence-1, vocab)

  def save(self, checkpoint_dir: str) -> None:
    if not os.path.exists(checkpoint_dir):
      os.mkdir(checkpoint_dir)
    torch.save(self.state_dict(), f'{checkpoint_dir}/{self.name}.pth')

  def load(self, checkpoint_path: str):
    # In-place load the checkpoint to this model instance.
    self.load_state_dict(torch.load(checkpoint_path))


class DecoderOnlySublayer(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.relu = nn.ReLU()
    self.masked_attention_layer = nn.MultiheadAttention(config.num_embedding_features, config.num_heads, batch_first=True)
    self.masked_attention_layernorm = nn.LayerNorm(config.num_embedding_features)
    self.dense_in_layer = nn.Linear(config.num_embedding_features, config.num_inner_dense_features)
    self.dense_out_layer = nn.Linear(config.num_inner_dense_features, config.num_embedding_features)
    self.dense_layernorm = nn.LayerNorm(config.num_embedding_features)

  def forward(self, x: torch.Tensor, *, causal_mask: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence-1, d_model)
    # All intermediate outputs are the same shape.
    # Use the same input x to compute query, key and value projections
    attention_out, _ = self.masked_attention_layer(x, x, x, attn_mask=causal_mask, key_padding_mask=padding_mask, need_weights=False)
    x = self.masked_attention_layernorm(attention_out + x)
    dense_out = self.dense_out_layer(self.relu(self.dense_in_layer(x)))
    return self.dense_layernorm(dense_out + x)

class DecoderOnly(nn.Module):

  def __init__(self, config: Config):
    super().__init__()
    self.name = str(time.time()).replace(".", "_")

    self.config = config
    vocab_size = config.task.vocab_size

    self.positional_encoding: torch.Tensor
    positional_encoding = get_positional_encoding(
      sequence_length=config.task.max_sequence_length-1,  # we don't decode the last token
      num_embedding_features=self.config.num_embedding_features
    )[None, :, :]  # (1, sequence-1, d_model)
    self.register_buffer('positional_encoding', positional_encoding)

    self.embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.num_embedding_features)
    self.decoder_sublayers = nn.ModuleList([DecoderOnlySublayer(config) for _ in range(config.num_decoder_layers)])

    self.final_bias = nn.Parameter(torch.zeros(vocab_size))

  def forward(self, decoder_input: torch.Tensor, *, causal_mask: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    # x is of shape (batch, sequence-1)
    x = self.embedding_layer(decoder_input) * math.sqrt(self.config.num_embedding_features)  # (batch, sequence-1, d_model)
    x += self.positional_encoding  # broadcast over batch dimension

    for decoder_sublayer in self.decoder_sublayers:
      x = decoder_sublayer(x, causal_mask=causal_mask, padding_mask=padding_mask)

    # Project back to vocab space
    x = x @ self.embedding_layer.weight.T  # (batch, sequence-1, d_model) @ (d_model, vocab)
    x += self.final_bias

    # Return raw logits, you can softmax outside of this function, if needed
    return x  # (batch, sequence-1, vocab)

  def save(self, checkpoint_dir: str) -> None:
    if not os.path.exists(checkpoint_dir):
      os.mkdir(checkpoint_dir)
    torch.save(self.state_dict(), f'{checkpoint_dir}/{self.name}.pth')

  def load(self, checkpoint_path: str):
    # In-place load the checkpoint to this model instance.
    self.load_state_dict(torch.load(checkpoint_path))
