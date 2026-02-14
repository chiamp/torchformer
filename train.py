import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import Config, get_config
from inference import teacher_force_encoder_decoder_forward, teacher_force_decoder_only_forward
from layers import EncoderDecoder, DecoderOnly


def endless_dataloader(dataloader: DataLoader):
  # To get a dataset that you can sample batches from infinite amount of times.
  # Each time the dataloader is looped, the shuffle order is random.
  while True:
    for batch in dataloader:
      yield batch


def train_encoder_decoder(config: Config):
  torch.manual_seed(config.seed)

  train_dataloader, validation_dataloader = config.dataloaders
  train_dataloader, validation_dataloader = endless_dataloader(train_dataloader), endless_dataloader(validation_dataloader)

  model = EncoderDecoder(config)

  loss_fn = nn.CrossEntropyLoss(ignore_index=config.task.tokenizer.PAD_INDEX)
  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

  # Training loop
  start_time = time.time()
  max_num_train_epochs = config.max_num_train_epochs if (config.max_num_train_epochs is not None) else float('inf')

  epoch = 0
  patience_counter = 0
  lowest_validation_loss = float('inf')
  lowest_validation_loss_epoch = None
  prev_iteration_start_time = time.time()
  while (lowest_validation_loss > config.validation_loss_cutoff) and (epoch < max_num_train_epochs) and (patience_counter <= config.max_patience):
    model.train()

    train_input_batch, train_target_batch = next(train_dataloader)  # (batch, sequence)
    assert train_target_batch is not None

    optimizer.zero_grad()
    pred = teacher_force_encoder_decoder_forward(
      model,
      encoder_input=train_input_batch,
      decoder_input=train_target_batch[:, :-1],  # don't feed in EOS token
      config=config,
    )  # (batch, sequence-1, vocab)
    pred = torch.einsum('bsv->bvs', pred)  # torch loss function requires shape (batch, vocab, sequence-1)
    train_loss = loss_fn(pred, train_target_batch[:, 1:])  # don't predict SOS token
    train_loss.backward()
    optimizer.step()

    if epoch % config.eval_every_n_epochs == 0:
      model.eval()
      with torch.no_grad():
        validation_input_batch, validation_target_batch = next(validation_dataloader)  # (batch, sequence)
        pred = teacher_force_encoder_decoder_forward(
          model,
          encoder_input=validation_input_batch,
          decoder_input=validation_target_batch[:, :-1],  # don't feed in EOS token
          config=config,
        )
        pred = torch.einsum('bsv->bvs', pred)  # torch loss function requires shape (batch, vocab, sequence-1)
        validation_loss = loss_fn(pred, validation_target_batch[:, 1:])
        if validation_loss >= lowest_validation_loss:
          patience_counter += 1
        else:
          lowest_validation_loss = validation_loss
          lowest_validation_loss_epoch = epoch
          model.save(f'checkpoints/{config.task_name}')
          patience_counter = 0
        print(f'Epoch: {epoch}\tTrain loss: {train_loss}\tValidation loss {validation_loss}\tDuration: {round((time.time()-prev_iteration_start_time)/60, 2)} minutes')
        prev_iteration_start_time = time.time()
    epoch += 1

  print(f'\nLowest validation loss {lowest_validation_loss} reached at epoch {lowest_validation_loss_epoch}.')
  print(f'Training converged in {(time.time()-start_time)/60} minutes.')


def train_decoder_only(config: Config):
  torch.manual_seed(config.seed)

  train_dataloader, validation_dataloader = config.dataloaders
  train_dataloader, validation_dataloader = endless_dataloader(train_dataloader), endless_dataloader(validation_dataloader)

  model = DecoderOnly(config)

  loss_fn = nn.CrossEntropyLoss(ignore_index=config.task.tokenizer.PAD_INDEX)
  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

  def compute_loss(pred, label):
    # Mask out the loss components derived from the outputted prompt tokens up until (and including) the outputted separator token.
    # [prompt1, prompt2, SEP, response1, response2] --> [0, 0, 1, 0, 0]
    separator_mask = (label==config.task.tokenizer.SEP_INDEX)
    # [prompt1, prompt2, SEP, response1, response2] --> [0, 0, 1, 1, 1]
    response_mask_including_separator = torch.cumsum(separator_mask.int(), dim=1)
    # [prompt1, prompt2, SEP, response1, response2] --> [1, 1, 0, 1, 1]
    non_separator_mask = ~separator_mask
    # [prompt1, prompt2, SEP, response1, response2] --> [0, 0, 0, 1, 1]
    prompt_mask = (response_mask_including_separator > 0) & non_separator_mask
    label = label.clone()
    label[~prompt_mask] = config.task.tokenizer.PAD_INDEX
    return loss_fn(pred, label)

  # Training loop
  start_time = time.time()
  max_num_train_epochs = config.max_num_train_epochs if (config.max_num_train_epochs is not None) else float('inf')

  epoch = 0
  patience_counter = 0
  lowest_validation_loss = float('inf')
  lowest_validation_loss_epoch = None
  prev_iteration_start_time = time.time()
  while (lowest_validation_loss > config.validation_loss_cutoff) and (epoch < max_num_train_epochs) and (patience_counter <= config.max_patience):
    model.train()

    train_input_batch, *_ = next(train_dataloader)  # (batch, sequence)

    optimizer.zero_grad()
    pred = teacher_force_decoder_only_forward(
      model,
      decoder_input=train_input_batch[:, :-1],  # don't feed in EOS token
      config=config,
    )  # (batch, sequence-1, vocab)
    pred = torch.einsum('bsv->bvs', pred)  # torch loss function requires shape (batch, vocab, sequence-1)
    train_loss = compute_loss(pred, train_input_batch[:, 1:])  # don't predict SOS token
    train_loss.backward()
    optimizer.step()

    if epoch % config.eval_every_n_epochs == 0:
      model.eval()
      with torch.no_grad():
        validation_input_batch, *_ = next(validation_dataloader)  # (batch, sequence)
        pred = teacher_force_decoder_only_forward(
          model,
          decoder_input=validation_input_batch[:, :-1],  # don't feed in EOS token
          config=config,
        )
        pred = torch.einsum('bsv->bvs', pred)  # torch loss function requires shape (batch, vocab, sequence-1)
        validation_loss = compute_loss(pred, validation_input_batch[:, 1:])
        if validation_loss >= lowest_validation_loss:
          patience_counter += 1
        else:
          lowest_validation_loss = validation_loss
          lowest_validation_loss_epoch = epoch
          model.save(f'checkpoints/{config.task_name}')
          patience_counter = 0
        print(f'Epoch: {epoch}\tTrain loss: {train_loss}\tValidation loss {validation_loss}\tDuration: {round((time.time()-prev_iteration_start_time)/60, 2)} minutes')
        prev_iteration_start_time = time.time()
    epoch += 1

  print(f'\nLowest validation loss {lowest_validation_loss} reached at epoch {lowest_validation_loss_epoch}.')
  print(f'Training converged in {(time.time()-start_time)/60} minutes.')


if __name__ == '__main__':
  train_encoder_decoder(
    get_config('string_reverse_encoder_decoder')
  )
  # train_encoder_decoder(
  #   get_config('addition_encoder_decoder')
  # )

  # train_decoder_only(
  #   get_config('string_reverse_decoder_only')
  # )
  # train_decoder_only(
  #   get_config('addition_decoder_only')
  # )

