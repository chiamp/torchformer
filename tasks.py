from typing import Literal

import functools

import json
import dataclasses

import torch

from data import load_data
from tokenizer import Tokenizer, get_tokenizer


TaskName = Literal[
  'string_reverse_encoder_decoder',
  'string_reverse_decoder_only',
  'addition_encoder_decoder',
  'addition_decoder_only',
]


@dataclasses.dataclass
class Task:
  name: TaskName

  @functools.cached_property
  def tokenizer(self) -> type[Tokenizer]:
    return get_tokenizer(self.name)

  @functools.cached_property
  def vocab_size(self) -> int:
    return self.tokenizer.VOCAB_SIZE

  @functools.cached_property
  def max_sequence_length(self) -> int:
    with open(f'data/{self.name}/max_sequence_length.json', 'r') as file:
      max_sequence_length = json.load(file)
    return max_sequence_length

  @functools.cached_property
  def data(self) -> tuple[torch.Tensor, torch.Tensor | None]:
    return load_data(self.name)
