import json

import torch

from config import Config, get_config
from layers import DecoderOnly, EncoderDecoder
from inference import make_encoder_decoder_autoregressive_decode_fn, make_decoder_only_autoregressive_decode_fn


def eval_encoder_decoder_autoregressive_decoding(config: Config, checkpoint_name: str):
  with open(f'data/{config.task.name}/max_sequence_length.json', 'r') as file:
    max_sequence_length = json.load(file)

  print(
    '\n'.join(
      [
        f'Input sample sequences for the {config.task} task.',
        f'Max sequence length is {max_sequence_length-2}.',  # make room for SOS and EOS tokens
        'After entering your sample sequence, press Enter to submit it.',
        'Press Enter on an empty string to finish submitting sequences\n',
      ]
    )
  )

  sequences: list[list[int]] = []

  sequence = input('')
  while sequence:
    sequence = config.task.tokenizer.SOS + sequence + config.task.tokenizer.EOS
    if len(sequence) > max_sequence_length:
      print('Input sequence is too long')
    else:
      sequence += (max_sequence_length - len(sequence)) * config.task.tokenizer.PAD
      assert len(sequence) == max_sequence_length, (sequence, len(sequence), max_sequence_length)
      sequences.append(config.task.tokenizer.encode(sequence))
    sequence = input('')

  input_sequences = torch.tensor(sequences).int()  # (batch, sequence)

  # Load trained parameters
  model = EncoderDecoder(config)
  model.load(f'checkpoints/{config.task.name}/{checkpoint_name}.pth')

  encoder_decoder_autoregressive_decode = make_encoder_decoder_autoregressive_decode_fn(config)
  output_sequences = encoder_decoder_autoregressive_decode(model, input_sequences)  # (batch, sequence)

  for i in range(output_sequences.shape[0]):
    output_sequence = config.task.tokenizer.decode(output_sequences[i, :].tolist())
    start = output_sequence.index(config.task.tokenizer.SOS) if (config.task.tokenizer.SOS in output_sequence) else -1
    end = output_sequence.index(config.task.tokenizer.EOS) if (config.task.tokenizer.EOS in output_sequence) else None
    if end is None:
      print(output_sequence[start+1:])
    else:
      print(output_sequence[start+1:end])
  print()


def eval_decoder_only_autoregressive_decoding(config: Config, checkpoint_name: str):
  with open(f'data/{config.task.name}/max_sequence_length.json', 'r') as file:
    max_sequence_length = json.load(file)
  # max_sequence_length is always odd, and sep_index is always the middle index
  sep_index = max_sequence_length // 2

  print(
    '\n'.join(
      [
        f'Input sample sequences for the {config.task} task.',
        f'Max sequence length is {max_sequence_length-2}.',  # make room for SOS and EOS tokens
        'After entering your sample sequence, press Enter to submit it.',
        'Press Enter on an empty string to finish submitting sequences\n',
      ]
    )
  )

  sequences: list[list[int]] = []

  sequence = input('')
  while sequence:
    sequence = config.task.tokenizer.SOS + sequence
    if len(sequence) > max_sequence_length:
      print('Input sequence is too long')
    else:
      front_padding = (sep_index - len(sequence)) * config.task.tokenizer.PAD
      sequence = front_padding + sequence + config.task.tokenizer.SEP
      sequence += (max_sequence_length - len(sequence)) * config.task.tokenizer.PAD
      assert len(sequence) == max_sequence_length, (sequence, len(sequence), max_sequence_length)
      sequences.append(config.task.tokenizer.encode(sequence))
    sequence = input('')

  input_sequences = torch.tensor(sequences).int()[:, :-1]  # (batch, sequence-1)

  # Load trained parameters
  model = DecoderOnly(config)
  model.load(f'checkpoints/{config.task.name}/{checkpoint_name}.pth')

  decoder_only_autoregressive_decode = make_decoder_only_autoregressive_decode_fn(config)
  output_sequences = decoder_only_autoregressive_decode(model, input_sequences)  # (batch, sequence)

  for i in range(output_sequences.shape[0]):
    output_sequence = config.task.tokenizer.decode(output_sequences[i, :].tolist())
    start = output_sequence.index(config.task.tokenizer.SEP) if (config.task.tokenizer.SEP in output_sequence) else -1
    end = output_sequence.index(config.task.tokenizer.EOS) if (config.task.tokenizer.EOS in output_sequence) else None
    if end is None:
      print(output_sequence[start+1:])
    else:
      print(output_sequence[start+1:end])
  print()


if __name__ == '__main__':
  task = 'string_reverse_encoder_decoder'
  checkpoint_name = '1771038266_866527'
  # task = 'addition_encoder_decoder'
  # checkpoint_name = '1771039182_878644'
  config = get_config(task)
  eval_encoder_decoder_autoregressive_decoding(config, checkpoint_name)

  # task = 'string_reverse_decoder_only'
  # checkpoint_name = '1771038285_287934'
  # task = 'addition_decoder_only'
  # checkpoint_name = '1771036469_783777'
  # config = get_config(task)
  # eval_decoder_only_autoregressive_decoding(config, checkpoint_name)

