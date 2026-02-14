import torch
from torch import nn


seed = 1
torch.manual_seed(seed)


num_in_features = 5  # 1
num_out_features = 3  # 1

min_val = -10
max_val = 10
n_samples = 10

scale = max_val - min_val

real_w = scale * torch.rand(size=(num_in_features, num_out_features)) + min_val  # (in_features, out_features)
real_b = scale * torch.rand(size=(num_out_features,)) + min_val

print(f'Real w: {real_w.T}')
print(f'Real b: {real_b.T}')


def generate_data():
  x = scale * torch.rand(size=(n_samples, num_in_features)) + min_val  # (batch, in_features)
  y = torch.matmul(x, real_w) + real_b
  return x, y

x, y = generate_data()


class Model(nn.Module):
  def __init__(self):
    super().__init__()
    self.linear = nn.Linear(num_in_features, num_out_features)
  def forward(self, x):
    return self.linear(x)

model = Model()

loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(params=model.parameters(), lr=1e-3)

model.eval()
with torch.no_grad():
  pred = model(x)
  loss = loss_fn(pred, y)
  print(f'\nInitial loss: {loss}\tParameters: {model.state_dict()}')

model.train()
num_train_steps = 10000
for i in range(1, int(num_train_steps)+1):
  optimizer.zero_grad()
  pred = model(x)
  loss = loss_fn(pred, y)
  loss.backward()
  optimizer.step()
  if i % 1000 == 0:
    print(f'Step: {i}\tLoss: {loss}\tParameters: {model.state_dict()}')

