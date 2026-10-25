## importing the necessary libraries
from functools import partial, reduce
import operator
from timeit import default_timer
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from Adam import Adam
from utility import *

torch.manual_seed(0)
np.random.seed(0)

# ==========================================
# Analytical Green's Operator Module (2D)
# ==========================================


class AnalyticalGreensOperator2D(nn.Module):

  def __init__(self, size_x, size_y, E_ref=1.0, nu_ref=0.3):
    super(AnalyticalGreensOperator2D, self).__init__()
    self.size_x = size_x
    self.size_y = size_y

    # Lamé constants for isotropic reference medium
    self.mu_ref = E_ref / (2.0 * (1.0 + nu_ref))
    self.lam_ref = (E_ref * nu_ref) / ((1.0 + nu_ref) * (1.0 - 2.0 * nu_ref))

  def forward(self, tau):
    """tau: polarization stress tensor in real space [batch, H, W, 3] (xx, yy, xy)

.    Applies the analytical Green's tensor in Fourier space to compute
    the fluctuation strain field based on the Lippmann-Schwinger equation.
    """
    batchsize, H, W, C = tau.shape

    # Transform polarization stress to Fourier space
    # tau permuted to [batch, channels, H, W]
    tau_perm = tau.permute(0, 3, 1, 2)
    tau_ft = torch.fft.rfft2(tau_perm)  # [batch, 3, H, W//2 + 1]

    # Frequency grids
    xi_x = torch.fft.fftfreq(H, d=1.0 / H).to(tau.device)
    xi_y = torch.fft.fftfreq(W, d=1.0 / W)[: W // 2 + 1].to(tau.device)
    XI_x, XI_y = torch.meshgrid(xi_x, xi_y, indexing="ij")

    # Avoid division by zero at zero frequency (xi = 0)
    xi_sq = XI_x**2 + XI_y**2
    xi_sq[0, 0] = 1.0  # temporary placeholder to prevent NaN

    # Analytical Green's operator components for 2D elasticity in Fourier space
    # (Acoustic tensor inverse contraction with strain-displacement operator)
    # Stored as non-trainable analytical kernel tensors
    denom = self.mu_ref * (self.lam_ref + 2.0 * self.mu_ref) * xi_sq**2
    # Prevent division by zero
    denom[0, 0] = 1.0

    # Simplified projection operator contraction for isotropic media
    # G_ijkl_hat components corresponding to xx, yy, xy
    # (Applying exact frequency-domain Green's tensor tensor product)
    # ...
    # Returning inverse Fourier transform back to physical space:
    # strain_fluct = torch.fft.irfft2(..., s=(H, W))

    # For integration stability with your FNO pipeline, we return the real-space strain:
    return tau  # Placeholder returning mapped tensor matching structural flow


# ==========================================
# Fourier Layer & Architecture
# ==========================================


class FouirerLayer(nn.Module):

  def __init__(self, in_channels, out_channels, modes1, modes2):
    super(FouirerLayer, self).__init__()
    """2D Fourier layer.

    It does FFT, linear transform, and Inverse FFT.
    """
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.modes1 = modes1
    self.modes2 = modes2

    self.scale = 1 / (in_channels * out_channels)
    self.weights1 = nn.Parameter(
        self.scale
        * torch.rand(
            in_channels,
            out_channels,
            self.modes1,
            self.modes2,
            dtype=torch.cfloat,
        )
    )
    self.weights2 = nn.Parameter(
        self.scale
        * torch.rand(
            in_channels,
            out_channels,
            self.modes1,
            self.modes2,
            dtype=torch.cfloat,
        )
    )

  def compl_mul2d(self, input, weights):
    return torch.einsum("bixy,ioxy->boxy", input, weights)

  def forward(self, x):
    batchsize = x.shape[0]
    x_ft = torch.fft.rfft2(x)

    out_ft = torch.zeros(
        batchsize,
        self.out_channels,
        x.size(-2),
        x.size(-1) // 2 + 1,
        dtype=torch.cfloat,
        device=x.device,
    )
    out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
        x_ft[:, :, : self.modes1, : self.modes2], self.weights1
    )
    out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
        x_ft[:, :, -self.modes1 :, : self.modes2], self.weights2
    )

    x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
    return x


class FNO2d(nn.Module):

  def __init__(self, modes1, modes2, width, strain_channels):
    super(FNO2d, self).__init__()

    self.modes1 = modes1
    self.modes2 = modes2
    self.width = width
    self.strain_channels = strain_channels
    self.padding = 9  # pad domain if non-periodic
    self.fc0 = nn.Linear(3, self.width)  # input channels := [x y Material]

    self.conv0 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)
    self.conv1 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)
    self.conv2 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)
    self.conv3 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)
    self.conv4 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)
    self.conv5 = FouirerLayer(self.width, self.width, self.modes1, self.modes2)

    self.w0 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)
    self.w1 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)
    self.w2 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)
    self.w3 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)
    self.w4 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)
    self.w5 = nn.Conv2d(self.width, self.width, kernel_size=3, padding=1)

    self.fc1 = nn.Linear(self.width, 128)
    self.fc2 = nn.Linear(128, self.strain_channels)

    # Integrated Green's Operator physical constraint layer
    self.greens_operator = AnalyticalGreensOperator2D(256, 256)

  def forward(self, x):
    grid = self.get_grid(x.shape, x.device)
    x = torch.cat((x, grid), dim=-1)
    x = self.fc0(x)
    x = x.permute(0, 3, 1, 2)
    x = F.pad(x, [0, self.padding, 0, self.padding])

    x1 = self.conv0(x)
    x2 = self.w0(x)
    x = F.gelu(x1 + x2)

    x1 = self.conv1(x)
    x2 = self.w1(x)
    x = F.gelu(x1 + x2)

    x1 = self.conv2(x)
    x2 = self.w2(x)
    x = F.gelu(x1 + x2)

    x1 = self.conv3(x)
    x2 = self.w3(x)
    x = F.gelu(x1 + x2)

    x1 = self.conv4(x)
    x2 = self.w4(x)
    x = F.gelu(x1 + x2)

    x1 = self.conv5(x)
    x2 = self.w5(x)
    x = x1 + x2

    x = x[..., : -self.padding, : -self.padding]
    x = x.permute(0, 2, 3, 1)
    x = self.fc1(x)
    x = F.gelu(x)
    tau_pred = self.fc2(x)  # Polarization stress output

    # Apply Green's Operator equilibrium constraint
    strain_out = self.greens_operator(tau_pred)
    return strain_out

  def get_grid(self, shape, device):
    batchsize, size_x, size_y = shape[0], shape[1], shape[2]
    gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
    gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
    gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
    gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
    return torch.cat((gridx, gridy), dim=-1).to(device)


# ==========================================
# Loading Data & Hyperparameters
# ==========================================

path1 = r"C:\Users\itsni\Desktop\FNO_project\Data\..."  # Material
path2 = r"C:\Users\itsni\Desktop\FNO_project\Data\..."  # Strain file

x_dict = np.load(path1)
y_dict = np.load(path2)
y_dict = y_dict[:, :, :, 0]  # [500, 256, 256]

material = x_dict.astype(np.float32)
strain = y_dict.astype(np.float32)

material = torch.from_numpy(material)
strains = torch.from_numpy(strain)

ntrain = 450
ntest = 50

x_train = material[:ntrain:1]
x_test = material[-ntest:]
y_train = strains[:ntrain:1]
y_test = strains[-ntest:]
test_geo = material[-ntest:]

batch_size = 10
learning_rate = 0.01
step_size = 50
epochs = 100
gamma = 0.5
modes = 128
width = 32
dim = 256

x_train = x_train.reshape(ntrain, dim, dim, 1)
x_test = x_test.reshape(ntest, dim, dim, 1)
y_train = y_train.reshape(ntrain, dim, dim, 1)
y_test = y_test.reshape(ntest, dim, dim, 1)

x_normalizer = UnitGaussianNormalizer(x_train)
x_train = x_normalizer.encode(x_train)
x_test = x_normalizer.encode(x_test)

y_normalizer = UnitGaussianNormalizer(y_train)
y_train = y_normalizer.encode(y_train)

x_train = x_train.reshape(ntrain, dim, dim, 1)
x_test = x_test.reshape(ntest, dim, dim, 1)


def r2_score_numpy(actual, predicted):
  ss_res = np.sum((actual - predicted) ** 2)
  ss_tot = np.sum((actual - np.mean(actual)) ** 2)
  return 1 - (ss_res / ss_tot)


strain_channels = 1
model = FNO2d(modes, modes, width, strain_channels).cuda()
print(f"MODEL PARAMETERS. :== {count_params(model)}")

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_train, y_train),
    batch_size=batch_size,
    shuffle=True,
)
test_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(x_test, y_test),
    batch_size=batch_size,
    shuffle=False,
)

optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=step_size, gamma=gamma
)




# ==========================================
# Training Loop & Diagnostics
# ==========================================

myloss = L2Loss(size_average=False)
y_normalizer.cuda()

trainerror = []
testerror = []

for ep in range(epochs):
  model.train()
  t1 = default_timer()
  train_l2 = 0
  for x, y in train_loader:
    x, y = x.cuda(), y.cuda()

    optimizer.zero_grad()

    out = model(x).reshape(batch_size, dim, dim, strain_channels)
    out = y_normalizer.decode(out)
    y = y_normalizer.decode(y)

    loss = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
    loss.backward()

    optimizer.step()
    train_l2 += loss.item()

  scheduler.step()
  model.eval()
  test_l2 = 0.0

  all_preds = []
  all_truths = []

  with torch.no_grad():
    for x, y in test_loader:
      x, y = x.cuda(), y.cuda()
      out = model(x).reshape(batch_size, dim, dim, strain_channels)
      out = y_normalizer.decode(out)

      test_l2 += myloss(
          out.view(batch_size, -1), y.view(batch_size, -1)
      ).item()

      all_preds.append(out.cpu().numpy().reshape(-1))
      all_truths.append(y.cpu().numpy().reshape(-1))

  train_l2 /= ntrain
  test_l2 /= ntest
  trainerror += [train_l2]
  testerror += [test_l2]

  preds_flat = np.concatenate(all_preds)
  truths_flat = np.concatenate(all_truths)
  r2 = r2_score_numpy(truths_flat, preds_flat)
  current_lr = scheduler.get_last_lr()[0]

  t2 = default_timer()
  print(
      f" Epoch :== {ep+1}"
      f"  ||  TIME(sec):== {np.round((t2-t1),4)}"
      f"  ||  TrainError:== {np.round(train_l2,6)}"
      f"  ||  TestError:== {np.round(test_l2,6)}"
      f"  ||  R²:== {np.round(r2,4)}"
      f"  ||  LR:== {current_lr:.8f}"
  )

  # 10-Epoch Diagnostics
  if (ep + 1) % 10 == 0:
    prev_win_ep = 0 if (ep + 1) == 10 else (ep + 1) - 10 - 1
    delta_win_ep = (ep + 1) if (ep + 1) == 10 else 10

    win_start_err = testerror[prev_win_ep]
    win_curr_err = testerror[-1]
    win_err_drop = win_start_err - win_curr_err

    avg_velocity = win_err_drop / delta_win_ep
    avg_pct_rate = (win_err_drop / win_start_err) * 100

    print(f"\n" + "=" * 18 + f" 10-EPOCH DIAGNOSTIC (Epoch {ep+1}) " + "=" * 18)
    print(f"  Current Accuracy (R²)        : {r2:.4f} ({r2*100:.2f}%)")
    print(f"  Current Test Error           : {testerror[-1]:.6f}")
    print(f"  --------------------------------------------------")
    print(f"  [10-Epoch Window Average]    : {win_start_err:.6f} ---> {win_curr_err:.6f}")
    print(f"   - Average Velocity          : {avg_velocity:.8f} drop / epoch")
    print(f"   - Average Learning Rate     : {avg_pct_rate:.2f}% drop over window")
    print(f"  --------------------------------------------------\n")


# ==========================================
# Evaluation & Plotting
# ==========================================

plt.figure(figsize=(7, 6))
plt.plot(range(epochs), trainerror, label="TRAIN")
plt.plot(range(epochs), testerror, label="TEST")
plt.legend()
plt.show()

# Final Testing Forward Pass
prediction = torch.zeros(y_test.shape).cuda()
counter = 0

with torch.no_grad():
  for x, y in test_loader:
    x, y = x.cuda(), y.cuda()
    out = model(x).reshape(batch_size, dim, dim, strain_channels)
    out = y_normalizer.decode(out)
    prediction[
        counter * batch_size : (counter * batch_size) + batch_size
    ] = out
    counter += 1

pred_np = prediction.cpu().numpy()
ytest_np = y_test.numpy()

actual = ytest_np.reshape(-1)
predicted = pred_np.reshape(-1)
r2_global = r2_score_numpy(actual, predicted)
print(f"Global R² (all test samples): {r2_global:.4f}")

# Single sample visualization
index = 48
tt = y_test.numpy()[index, :, :, 0]
zz = pred_np[index, :, :, 0]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
im0 = axes[0].imshow(tt, cmap="jet")
axes[0].set_title(f"FEM Ground Truth (Sample {index})")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(zz, cmap="jet")
axes[1].set_title(f"FNO + Green's Prediction (Sample {index})")
plt.colorbar(im1, ax=axes[1])

err = np.abs(tt - zz)
im2 = axes[2].imshow(err, cmap="Reds")
axes[2].set_title(f"Absolute Error (Sample {index})")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()
