from typing import Callable

import torch

from config import Config
from layers import EncoderDecoder, DecoderOnly, get_2d_causal_mask


def teacher_force_encoder_decoder_forward(model: EncoderDecoder, *, encoder_input: torch.Tensor, decoder_input: torch.Tensor, config: Config) -> torch.Tensor:
  # encoder_input is of shape (batch, sequence)
  # decoder_input is of shape (batch, sequence-1)

  # match the sequence length of the decoder input, which is 1 less than max_sequence_length, because we don't predict the output of the last input token
  causal_mask = get_2d_causal_mask(config.task.max_sequence_length-1)  # (sequence-1, sequence-1); i.e. (sequence_q, sequence_q)
  padding_mask = encoder_input==config.task.tokenizer.PAD_INDEX  # (batch, sequence), i.e. (batch, sequence_k)
  output = model(encoder_input, decoder_input, causal_mask=causal_mask, padding_mask=padding_mask)
  return output  # (batch, sequence-1, vocab)

def teacher_force_decoder_only_forward(model: DecoderOnly, *, decoder_input: torch.Tensor, config: Config) -> torch.Tensor:
  # decoder_input is of shape (batch, sequence-1)

  # match the sequence length of the decoder input, which is 1 less than max_sequence_length, because we don't predict the output of the last input token
  causal_mask = get_2d_causal_mask(config.task.max_sequence_length-1)  # (sequence-1, sequence-1); i.e. (sequence_q, sequence_q)
  padding_mask = decoder_input==config.task.tokenizer.PAD_INDEX  # (batch, sequence), i.e. (batch, sequence_k)
  # NEW: Prevent NaN by always allowing every token to at least look at index 0
  padding_mask[:, 0] = False
  output = model(decoder_input, causal_mask=causal_mask, padding_mask=padding_mask)
  return output  # (batch, sequence-1, vocab)


def make_encoder_decoder_autoregressive_decode_fn(config: Config) -> Callable[[EncoderDecoder, torch.Tensor], torch.Tensor]:
  def encoder_decoder_autoregressive_decode(model: EncoderDecoder, encoder_input: torch.Tensor) -> torch.Tensor:
    # encoder_input is of shape (batch, sequence)
    batch_size, max_sequence_length = encoder_input.shape

    decoder_input = torch.ones((batch_size, max_sequence_length-1)).int() * config.task.tokenizer.PAD_INDEX  # don't predict final input token
    decoder_input[:, 0] = config.task.tokenizer.SOS_INDEX

    for i in range(max_sequence_length-1):
      output_sequence = teacher_force_encoder_decoder_forward(
        model,
        encoder_input=encoder_input,
        decoder_input=decoder_input,
        config=config,
      )  # (batch, sequence-1, vocab)
      # greedy decoding
      output_sequence = output_sequence.argmax(dim=-1)  # (batch, sequence-1)
      if (i+1) < decoder_input.shape[1]:  # cannot add the last outputted token to decoder_input, since its of shape (batch, sequence-1)
        decoder_input[:, i+1] = output_sequence[:, i]

    # concatenate the final predicted output token and return it
    return torch.cat((decoder_input, output_sequence[:, i:]), dim=1)  # (batch, sequence)

  return encoder_decoder_autoregressive_decode

def make_decoder_only_autoregressive_decode_fn(config: Config) -> Callable[[DecoderOnly, torch.Tensor], torch.Tensor]:
  def decoder_only_autoregressive_decode(model: DecoderOnly, decoder_input: torch.Tensor) -> torch.Tensor:
    # decoder_input is of shape (batch, sequence-1)
    sequence_length = decoder_input.shape[1]

    sep_index = decoder_input[0].tolist().index(config.task.tokenizer.SEP_INDEX)
    sep_array = decoder_input==config.task.tokenizer.SEP_INDEX
    # Make sure the separator character only shows up once and in the same column index
    assert (sep_array[:, sep_index]).all()
    assert (sep_array[:, :sep_index]==False).all()
    assert (sep_array[:, sep_index+1:]==False).all()

    # Start extracting decoded tokens from the index corresponding to the inputted separator character
    for i in range(sep_index, sequence_length):
      output_sequence = teacher_force_decoder_only_forward(
        model,
        decoder_input=decoder_input,
        config=config,
      )  # (batch, sequence-1, vocab)
      # greedy decoding
      output_sequence = output_sequence.argmax(dim=-1)  # (batch, sequence-1)
      if (i+1) < decoder_input.shape[1]:  # cannot add the last outputted token to decoder_input, since its of shape (batch, sequence-1)
        decoder_input[:, i+1] = output_sequence[:, i]

    # concatenate the final predicted output token and return it
    return torch.cat((decoder_input, output_sequence[:, i:]), dim=1)  # (batch, sequence)

  return decoder_only_autoregressive_decode
