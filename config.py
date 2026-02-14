import functools
import dataclasses

from torch.utils.data import TensorDataset, DataLoader, random_split

from tasks import Task, TaskName
from data import compute_dataset_entropy


@dataclasses.dataclass(kw_only=True)
class Config:
  task_name: TaskName

  # Dataset
  batch_size: int
  train_split_ratio: float  # how much of the dataset to allocate for the train dataset and the rest to the validation dataset

  # Train loop
  lr: float  # learning rate
  validation_loss_cutoff: float  # if the validation loss reaches this cutoff or below, terminate training
  max_num_train_epochs: int | None  # if None, training will continue forever until one of the other termination conditions trigger
  max_patience: int  # if the validation loss doesn't improve after max_patience, terminate training
  eval_every_n_epochs: int

  # Model params
  num_embedding_features: int  # d_model
  # num_query_key_features: int  # d_k
  # num_value_features: int  # d_v
  num_heads: int
  num_inner_dense_features: int  # d_ff
  num_encoder_layers: int  # n
  num_decoder_layers: int  # n

  seed: int

  @functools.cached_property
  def task(self) -> Task:
    return Task(self.task_name)

  @functools.cached_property
  def dataloaders(self) -> tuple[DataLoader, DataLoader]:
    input_sequences, target_sequences = self.task.data  # (batch, sequence)

    num_train_samples = round(input_sequences.shape[0] * self.train_split_ratio)
    num_validation_samples = input_sequences.shape[0] - num_train_samples

    if target_sequences is None:
      train_max_entropy, train_marginal_entropy = compute_dataset_entropy(input_sequences[:, 1:], self.task.tokenizer.PAD_INDEX)
      full_dataset = TensorDataset(input_sequences)
    else:
      train_max_entropy, train_marginal_entropy = compute_dataset_entropy(target_sequences[:, 1:], self.task.tokenizer.PAD_INDEX)
      full_dataset = TensorDataset(input_sequences, target_sequences)
    print(f'Dataset max entropy: {train_max_entropy}\tDataset marginal entropy: {train_marginal_entropy}')

    train_subset, validation_subset = random_split(full_dataset, [num_train_samples, num_validation_samples])
    train_dataloader = DataLoader(train_subset, batch_size=self.batch_size, shuffle=True)
    validation_dataloader = DataLoader(validation_subset, batch_size=num_validation_samples)

    return train_dataloader, validation_dataloader


def get_config(task_name: TaskName) -> Config:
  return Config(
    task_name=task_name,
    batch_size=64,
    train_split_ratio=0.9,
    lr=1e-3,
    validation_loss_cutoff=0.03,
    max_num_train_epochs=None,
    max_patience=20,
    eval_every_n_epochs=1000,
    num_embedding_features=128,
    num_heads=2,
    num_inner_dense_features=2048,
    num_encoder_layers=2,
    num_decoder_layers=2,
    seed=0,
  )

