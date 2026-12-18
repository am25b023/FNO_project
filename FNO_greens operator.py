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

# ==========================================================
# [GREEN] SETTINGS FOR THE GREEN'S-OPERATOR LAYER  (edit here)
# ==========================================================
STRAIN_CHANNELS = 1  # 1 -> predict eps_xx only; 3 -> eps_xx, eps_yy, eps_xy
E0 = [1.0e-4, 0.0, 0.0]  # applied macroscopic strain (xx, yy, xy), from your data means
STRAIN_SCALE = E0[0]  # strains are divided by this so that the mean strain is 1
E_REF = 1.0  # reference-medium Young's modulus (any positive value works)
NU_REF = 0.3  # reference-medium Poisson ratio
PLANE_STRESS = False  # False = plane strain lambda, True = plane stress lambda
SHEAR_ENGINEERING = False  # True if channel 2 of ec100_out is gamma_xy = 2*eps_xy
E_PHASE = (1.0, 100.0)  # (E of map value 0, E of map value 1): value 1 is the stiff phase (detected from your data), contrast 100.
# Only the ratio matters. Used by the divergence test on the TRUE stress C(x):eps
NU_PHASE = 0.3  # Poisson ratio of the real phases


class FouirerLayer(nn.Module):

  def __init__(self, in_channels, out_channels, modes1, modes2):
    super(FouirerLayer, self).__init__()

    """2D Fourier layer. It does FFT, linear transform, and Inverse FFT."""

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

  # Complex multiplication
  def compl_mul2d(self, input, weights):
    # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
    return torch.einsum("bixy,ioxy->boxy", input, weights)

  def forward(self, x):
    batchsize = x.shape[0]
    # Compute Fourier coeffcients up to factor of e^(- something constant)
    x_ft = torch.fft.rfft2(x)

    # Multiply relevant Fourier modes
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

    # Return to physical space
    x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
    return x


class GreensStrain2D(nn.Module):
  """Fixed (non-trainable) Green's operator of a uniform reference medium.

  Input : polarization stress tau [B, H, W, 3] = (xx, yy, xy)
  Output: total strain  E0 - Gamma0 * tau  [B, H, W, 3] = (xx, yy, xy)

  Uses  v = N^-1 (tau . xi),  eps_fluct = -sym(xi (x) v),
  with the acoustic tensor N = mu |xi|^2 I + (lam + mu) xi xi^T.
  The result is a true strain field (compatible) and is in equilibrium with
  tau, for ANY tau the network produces.
  """

  def __init__(self, H, W, E_ref, nu_ref, E0, plane_stress=False,
               shear_engineering=False):
    super(GreensStrain2D, self).__init__()
    mu = E_ref / (2.0 * (1.0 + nu_ref))
    lam = E_ref * nu_ref / ((1.0 + nu_ref) * (1.0 - 2.0 * nu_ref))
    if plane_stress:
      lam = 2.0 * lam * mu / (lam + 2.0 * mu)
    a = (lam + mu) / (lam + 2.0 * mu)

    kx = torch.fft.fftfreq(H, d=1.0 / H)
    ky = torch.fft.rfftfreq(W, d=1.0 / W)
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    k2 = KX**2 + KY**2
    k2[0, 0] = 1.0  # xi = 0 -> everything below is multiplied by 0 anyway

    Nxx = (1.0 - a * KX**2 / k2) / (mu * k2)
    Nyy = (1.0 - a * KY**2 / k2) / (mu * k2)
    Nxy = (-a * KX * KY / k2) / (mu * k2)

    # Switch the operator off at the Nyquist bins (standard in FFT solvers):
    # a real field cannot carry them consistently.
    keep = torch.ones_like(k2)
    if H % 2 == 0:
      keep[KX.abs() == H // 2] = 0.0
    if W % 2 == 0:
      keep[KY.abs() == W // 2] = 0.0

    self.register_buffer("KX", KX)
    self.register_buffer("KY", KY)
    self.register_buffer("Nxx", Nxx * keep)
    self.register_buffer("Nyy", Nyy * keep)
    self.register_buffer("Nxy", Nxy * keep)
    self.register_buffer("E0", torch.tensor(E0, dtype=torch.float32).view(1, 1, 1, 3))
    self.shear_engineering = shear_engineering

  def forward(self, tau):
    B, H, W, _ = tau.shape
    t = torch.fft.rfft2(tau.permute(0, 3, 1, 2))  # [B, 3, H, W//2+1]
    tx = t[:, 0] * self.KX + t[:, 2] * self.KY  # (tau . xi)_x
    ty = t[:, 2] * self.KX + t[:, 1] * self.KY  # (tau . xi)_y
    vx = self.Nxx * tx + self.Nxy * ty
    vy = self.Nxy * tx + self.Nyy * ty
    exx = -self.KX * vx
    eyy = -self.KY * vy
    exy = -0.5 * (self.KX * vy + self.KY * vx)
    eps = torch.stack([exx, eyy, exy], dim=1)
    eps = torch.fft.irfft2(eps, s=(H, W)).permute(0, 2, 3, 1)  # [B, H, W, 3]
    if self.shear_engineering:
      eps = eps * torch.tensor([1.0, 1.0, 2.0], device=eps.device)
    return eps + self.E0  # E0 is in the same (scaled) units as the targets


class FNO2d(nn.Module):

  def __init__(self, modes1, modes2, width, strain_channels, dim=256):
    super(FNO2d, self).__init__()

    self.modes1 = modes1
    self.modes2 = modes2
    self.width = width
    self.strain_channels = strain_channels
    self.padding = 9  # pad the domain if input is non-periodic
    self.fc0 = nn.Linear(3, self.width)  ##input channels := [x y Material]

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
    # [GREEN] the network now outputs the polarization stress tau (3 channels),
    # and the fixed Green's layer turns it into strain.
    self.fc2 = nn.Linear(128, 3)  ## output channels := tau [xx,yy,xy]
    self.greens = GreensStrain2D(
        dim, dim, E_REF, NU_REF,
        [e / STRAIN_SCALE for e in E0],
        plane_stress=PLANE_STRESS,
        shear_engineering=SHEAR_ENGINEERING,
    )

  def forward(self, x):
    grid = self.get_grid(x.shape, x.device)
    x = torch.cat((x, grid), dim=-1)
    x = self.fc0(x)
    x = x.permute(0, 3, 1, 2)
    x = F.pad(x, [0, self.padding, 0, self.padding])

    x1 = self.conv0(x)
    x2 = self.w0(x)
    x = x1 + x2
    x = F.gelu(x)

    x1 = self.conv1(x)
    x2 = self.w1(x)
    x = x1 + x2
    x = F.gelu(x)

    x1 = self.conv2(x)
    x2 = self.w2(x)
    x = x1 + x2
    x = F.gelu(x)

    x1 = self.conv3(x)
    x2 = self.w3(x)
    x = x1 + x2
    x = F.gelu(x)

    x1 = self.conv4(x)
    x2 = self.w4(x)
    x = x1 + x2
    x = F.gelu(x)

    x1 = self.conv5(x)
    x2 = self.w5(x)
    x = x1 + x2

    x = x[..., : -self.padding, : -self.padding]
    x = x.permute(0, 2, 3, 1)
    x = self.fc1(x)
    x = F.gelu(x)
    tau = self.fc2(x)  # [GREEN] polarization stress
    eps = self.greens(tau)  # [GREEN] compatible, equilibrated strain
    self.last_tau, self.last_eps = tau.detach(), eps.detach()  # for physics checks
    return eps[..., : self.strain_channels]

  def get_grid(self, shape, device):
    batchsize, size_x, size_y = shape[0], shape[1], shape[2]
    gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
    gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
    gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
    gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
    return torch.cat((gridx, gridy), dim=-1).to(device)


##Loading data
# 1 strain components only
path1 = r"C:\Users\itsni\Desktop\BICONTINUOUS\ec100_inp.npy"  # Material
path2 = r"C:\Users\itsni\Desktop\BICONTINUOUS\ec100_out.npy"
# strain file

x_dict = np.load(path1)
y_dict = np.load(path2)
print(f"Input Shape:  {x_dict.shape}")
print(f"Truth Output Shape:  {y_dict.shape}")


# [GREEN] keep STRAIN_CHANNELS components (1 -> eps_xx only)
y_dict = y_dict[:, :, :, :STRAIN_CHANNELS]  # [500, 256, 256, C]
print(f"Extracted Strain Shape: {y_dict.shape}")


material = x_dict.astype(np.float32)
strain = (y_dict / STRAIN_SCALE).astype(np.float32)  # [GREEN] mean eps_xx = 1


## convert to Tensors
material = torch.from_numpy(material)
strains = torch.from_numpy(strain)

## Train and Test samples
ntrain = 450
ntest = 50


## Train and Test Split

## X - Input - Material Geometry
x_train = material[:ntrain:1]
x_test = material[-ntest:]

## Y - Output - Strains - 1 dimensional
y_train = strains[:ntrain:1]
y_test = strains[-ntest:]

test_geo = material[-ntest:]


## hyp par settings

batch_size = 10
learning_rate = 0.01
step_size = 50
epochs = 100
gamma = 0.5
modes = 128
width = 32


dim = 256  # image resolution

x_train = x_train.reshape(ntrain, dim, dim, 1)
x_test = x_test.reshape(ntest, dim, dim, 1)
y_train = y_train.reshape(ntrain, dim, dim, STRAIN_CHANNELS)
y_test = y_test.reshape(ntest, dim, dim, STRAIN_CHANNELS)


x_normalizer = UnitGaussianNormalizer(x_train)
x_train = x_normalizer.encode(x_train)
x_test = x_normalizer.encode(x_test)

# [GREEN] no y_normalizer: targets are already scaled by STRAIN_SCALE


x_train = x_train.reshape(ntrain, dim, dim, 1)
x_test = x_test.reshape(ntest, dim, dim, 1)

print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)


def r2_score_numpy(actual, predicted):
  ss_res = np.sum((actual - predicted) ** 2)
  ss_tot = np.sum((actual - np.mean(actual)) ** 2)
  return 1 - (ss_res / ss_tot)


strain_channels = STRAIN_CHANNELS
model = FNO2d(modes, modes, width, strain_channels, dim).cuda()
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

# Updated to StepLR with step_size=50 and gamma=0.5
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=step_size, gamma=gamma
)


import torch

# Print exact memory usage in Megabytes
print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
print(f"Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

# This is the 'Max' the card ever hit since the kernel started
print(f"Peak: {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")


import matplotlib.pyplot as plt
import numpy as np


def compute_rfft2_psd(field):
  """Computes power spectral density using rfft2 — same transform

  your FouirerLayer uses internally. No radial averaging,
  because your mode selection isn't radially symmetric.

  field: [256, 256] numpy array
  returns: psd [256, 129] matching rfft2 output shape exactly
  """
  field = field - field.mean()
  F = np.fft.rfft2(field)  # same as torch.fft.rfft2
  psd = np.abs(F) ** 2
  return psd  # shape [256, 129]


def energy_captured_by_modes(psd, modes1, modes2):
  """Replicates EXACTLY which entries your FouirerLayer keeps:

  out_ft[:, :modes1, :modes2]  (low rows)
  out_ft[:, -modes1:, :modes2] (high/negative rows)
  """
  total_energy = psd.sum()

  low_rows = psd[:modes1, :modes2].sum()
  high_rows = psd[-modes1:, :modes2].sum()

  # Avoid double-counting if modes1 large enough that low/high overlap
  if modes1 * 2 > psd.shape[0]:
    # overlapping region — recompute without double count
    captured = psd[:, :modes2].sum()  # all rows, since modes1 covers everything
  else:
    captured = low_rows + high_rows

  pct = 100 * captured / total_energy
  return pct


# ── Run across multiple modes settings, same PSD, no recomputation ──
psd = compute_rfft2_psd(material[0].numpy())  # compute ONCE

modes_to_check = [12, 20, 24, 32, 64, 100, 128]

for m in modes_to_check:
  pct = energy_captured_by_modes(psd, modes1=m, modes2=m)
  print(f"modes1=modes2={m:4d}  →  energy captured = {pct:.2f}%")

  ## ── Graph 1 — Energy Captured vs Modes (the curve you actually need) ──

psd = compute_rfft2_psd(material[0].numpy())

modes_range = np.arange(2, 129, 2)  # smooth curve, every 2 modes
energy_curve = [energy_captured_by_modes(psd, m, m) for m in modes_range]

plt.figure(figsize=(8, 5))
plt.plot(
    modes_range, energy_curve, marker="o", markersize=3, color="steelblue"
)
plt.axhline(
    y=90, color="red", linestyle="--", alpha=0.6, label="90% energy threshold"
)
plt.axvline(x=128, color="green", linestyle="--", alpha=0.6, label=" modes=128")
plt.axvline(x=64, color="green", linestyle="--", alpha=0.6, label=" modes=64")
plt.axvline(x=32, color="green", linestyle="--", alpha=0.6, label=" modes=32")
plt.axvline(x=16, color="green", linestyle="--", alpha=0.6, label="modes=16")
plt.xlabel("Mode Cutoff (modes1=modes2)")
plt.ylabel("Energy Captured (%)")
plt.title("Spectral Energy Captured vs Mode Cutoff\n(Material Input)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


myloss = L2Loss(size_average=False)

## ep wise error
trainerror = []
testerror = []

## Train Test Loop
for ep in range(epochs):
  model.train()
  t1 = default_timer()
  train_l2 = 0
  for x, y in train_loader:
    x, y = x.cuda(), y.cuda()

    optimizer.zero_grad()

    out = model(x).reshape(batch_size, dim, dim, strain_channels)

    loss = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
    loss.backward()

    optimizer.step()
    train_l2 += loss.item()

  scheduler.step()
  model.eval()
  test_l2 = 0.0

  # collect predictions for R² calculation
  all_preds = []
  all_truths = []

  with torch.no_grad():
    for x, y in test_loader:
      x, y = x.cuda(), y.cuda()
      out = model(x).reshape(batch_size, dim, dim, strain_channels)

      test_l2 += myloss(
          out.view(batch_size, -1), y.view(batch_size, -1)
      ).item()

      all_preds.append(out.cpu().numpy().reshape(-1))
      all_truths.append(y.cpu().numpy().reshape(-1))

  train_l2 /= ntrain
  test_l2 /= ntest
  trainerror += [train_l2]
  testerror += [test_l2]
  # R² and LR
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

  # ── 10-EPOCH AVERAGE & INSTANTANEOUS LEARNING DIAGNOSTIC ──
  if (ep + 1) % 10 == 0:
    # Determine starting index for 10-epoch window
    prev_win_ep = 0 if (ep + 1) == 10 else (ep + 1) - 10 - 1
    delta_win_ep = (ep + 1) if (ep + 1) == 10 else 10

    # 1. Window Average Metrics (Over last 10 epochs)
    win_start_err = testerror[prev_win_ep]
    win_curr_err = testerror[-1]
    win_err_drop = win_start_err - win_curr_err

    avg_velocity = win_err_drop / delta_win_ep
    avg_pct_rate = (win_err_drop / win_start_err) * 100

    # 2. Instantaneous Metrics (Single-step)
    if len(testerror) > 1:
      inst_velocity = testerror[-2] - testerror[-1]
      inst_pct_rate = (inst_velocity / testerror[-2]) * 100
    else:
      inst_velocity = 0.0
      inst_pct_rate = 0.0

    print(f"\n" + "=" * 18 + f" 10-EPOCH DIAGNOSTIC (Epoch {ep+1}) " + "=" * 18)
    print(f"  Current Accuracy (R²)        : {r2:.4f} ({r2*100:.2f}%)")
    print(f"  Current Test Error           : {testerror[-1]:.6f}")
    print(f"  --------------------------------------------------")
    print(f"  [10-Epoch Window Average]    : {win_start_err:.6f} ---> {win_curr_err:.6f}")
    print(f"   - Average Velocity          : {avg_velocity:.8f} drop / epoch")
    print(f"   - Average Learning Rate     : {avg_pct_rate:.2f}% drop over window")
    print(f"  --------------------------------------------------")

    print("=" * 68 + "\n")


# ==========================================================
# [PHYSICS CHECKS]  compatibility + divergence (equilibrium)
# Pure NumPy. Axis convention: arrays are [B, H, W, 3] with
# x = axis 1, y = axis 2 and channels (xx, yy, xy).
# ==========================================================
def _kgrid(H, W):
  kx = np.fft.fftfreq(H, 1.0 / H)[:, None]
  ky = np.fft.fftfreq(W, 1.0 / W)[None, :]
  keep = ((np.abs(kx) != H // 2) | (H % 2 == 1)) & (
      (np.abs(ky) != W // 2) | (W % 2 == 1)
  )  # drop Nyquist bins: a real field cannot carry them consistently
  return kx, ky, keep


def _rel(num, den):
  # num, den: [B, ...] -> mean over samples of ||num|| / ||den||
  n = np.sqrt((np.abs(num) ** 2).reshape(num.shape[0], -1).sum(axis=1))
  d = np.sqrt((np.abs(den) ** 2).reshape(den.shape[0], -1).sum(axis=1)) + 1e-30
  return float((n / d).mean())


def _dx(f):  # central difference along x (axis 1), periodic
  return 0.5 * (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1))


def _dy(f):  # central difference along y (axis 2), periodic
  return 0.5 * (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2))


def compatibility_error(eps, shear_engineering=False):
  """Saint-Venant: d2(exx)/dy2 + d2(eyy)/dx2 - 2 d2(exy)/dxdy = 0.

  Returns (spectral, finite_difference) relative residuals. 0 = compatible.
  """
  eps = np.asarray(eps, dtype=np.float64)
  B, H, W, _ = eps.shape
  fac = 1.0 if shear_engineering else 2.0
  kx, ky, keep = _kgrid(H, W)
  F = np.fft.fft2(eps, axes=(1, 2))
  r = (ky**2 * F[..., 0] + kx**2 * F[..., 1] - fac * kx * ky * F[..., 2]) * keep
  den = np.stack([ky**2 * F[..., 0] * keep, kx**2 * F[..., 1] * keep], axis=-1)
  spectral = _rel(r, den)

  exx, eyy, exy = eps[..., 0], eps[..., 1], eps[..., 2]
  d2y_exx = np.roll(exx, -1, 2) - 2 * exx + np.roll(exx, 1, 2)
  d2x_eyy = np.roll(eyy, -1, 1) - 2 * eyy + np.roll(eyy, 1, 1)
  d2xy_exy = _dx(_dy(exy))
  rf = d2y_exx + d2x_eyy - fac * d2xy_exy
  denf = np.stack([d2y_exx, d2x_eyy], axis=-1)
  return spectral, _rel(rf, denf)


def stress_from_strain(eps, material, E_phase, nu, plane_stress=False,
                       shear_engineering=False):
  """sigma = C(x) : eps with a two-phase map (E_phase = (E where 0, E where 1))."""
  eps = np.asarray(eps, dtype=np.float64)
  E = np.where(np.asarray(material).reshape(eps.shape[:3]) > 0.5,
               E_phase[1], E_phase[0]).astype(np.float64)
  mu = E / (2.0 * (1.0 + nu))
  lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
  if plane_stress:
    lam = 2.0 * lam * mu / (lam + 2.0 * mu)
  exx, eyy, exy = eps[..., 0], eps[..., 1], eps[..., 2]
  if shear_engineering:
    exy = 0.5 * exy
  return np.stack(
      [(lam + 2 * mu) * exx + lam * eyy,
       lam * exx + (lam + 2 * mu) * eyy,
       2.0 * mu * exy], axis=-1)


def divergence_error(sigma):
  """div(sigma) = 0: d(sxx)/dx + d(sxy)/dy = 0 and d(sxy)/dx + d(syy)/dy = 0.

  Returns (spectral, finite_difference) relative residuals. 0 = in equilibrium.
  """
  sigma = np.asarray(sigma, dtype=np.float64)
  B, H, W, _ = sigma.shape
  kx, ky, keep = _kgrid(H, W)
  S = np.fft.fft2(sigma, axes=(1, 2))
  rx = (kx * S[..., 0] + ky * S[..., 2]) * keep
  ry = (kx * S[..., 2] + ky * S[..., 1]) * keep
  num = np.sqrt(np.abs(rx) ** 2 + np.abs(ry) ** 2)
  den = np.sqrt(
      (np.abs(kx * S[..., 0]) ** 2 + np.abs(ky * S[..., 0]) ** 2
       + np.abs(kx * S[..., 1]) ** 2 + np.abs(ky * S[..., 1]) ** 2
       + 2 * (np.abs(kx * S[..., 2]) ** 2 + np.abs(ky * S[..., 2]) ** 2))
      * keep
  )
  spectral = float((np.sqrt((num**2).sum(axis=(1, 2))) /
                    (np.sqrt((den**2).sum(axis=(1, 2))) + 1e-30)).mean())

  fx = _dx(sigma[..., 0]) + _dy(sigma[..., 2])
  fy = _dx(sigma[..., 2]) + _dy(sigma[..., 1])
  denf = np.stack([_dx(sigma[..., 0]), _dy(sigma[..., 0]),
                   _dx(sigma[..., 1]), _dy(sigma[..., 1]),
                   np.sqrt(2) * _dx(sigma[..., 2]),
                   np.sqrt(2) * _dy(sigma[..., 2])], axis=-1)
  return spectral, _rel(np.stack([fx, fy], axis=-1), denf)


def run_physics_checks(eps_pred, tau_pred, material, eps_true=None,
                       E_phase=None, nu=0.3, plane_stress=False,
                       shear_engineering=False, E_ref=1.0, nu_ref=0.3):
  """eps_pred, tau_pred: [B,H,W,3] model outputs (all 3 channels)."""
  print("\n" + "=" * 22 + " PHYSICS CHECKS (test set) " + "=" * 22)
  print("(relative residuals: 0 = physics satisfied exactly; ~1 = not at all)\n")

  print("TEST 1  COMPATIBILITY  (strain must come from a displacement)")
  s, f = compatibility_error(eps_pred, shear_engineering)
  print(f"  model     : spectral {s:.3e}   finite-difference {f:.3e}")
  if eps_true is not None:
    s, f = compatibility_error(eps_true, shear_engineering)
    print(f"  FEM truth : spectral {s:.3e}   finite-difference {f:.3e}")
  else:
    print("  FEM truth : skipped (needs STRAIN_CHANNELS = 3)")

  print("\nTEST 2  DIVERGENCE / EQUILIBRIUM  (div sigma = 0)")
  sig_ref = stress_from_strain(eps_pred, np.zeros(eps_pred.shape[:3]),
                               (E_ref, E_ref), nu_ref, plane_stress,
                               shear_engineering) + np.asarray(tau_pred, dtype=np.float64)
  s, _ = divergence_error(sig_ref)
  print(f"  layer self-check, sigma = C0:eps + tau : spectral {s:.3e}"
        "   (should be ~0 by construction)")
  if E_phase is None:
    print("  true stress sigma = C(x):eps : skipped -> set E_PHASE = (E_phase0, E_phase1)")
  else:
    sig = stress_from_strain(eps_pred, material, E_phase, nu, plane_stress,
                             shear_engineering)
    s, f = divergence_error(sig)
    print(f"  model     : spectral {s:.3e}   finite-difference {f:.3e}")
    if eps_true is not None:
      sig_t = stress_from_strain(eps_true, material, E_phase, nu, plane_stress,
                                 shear_engineering)
      s, f = divergence_error(sig_t)
      print(f"  FEM truth : spectral {s:.3e}   finite-difference {f:.3e}")
    else:
      print("  FEM truth : skipped (needs STRAIN_CHANNELS = 3)")
  print("=" * 71 + "\n")


plt.figure(figsize=(7, 6))
plt.plot(range(epochs), trainerror, label="TRAIN")
plt.plot(range(epochs), testerror, label="TEST")
plt.legend()
plt.show()


# Average train and test error analysis
train_arr = np.array(trainerror)
test_arr = np.array(testerror)
diff_arr = test_arr - train_arr

print(
    f"TRAIN ERROR  → Mean: {train_arr.mean():.6f}  |"
    f"  Min: {train_arr.min():.6f}  |  Max: {train_arr.max():.6f}"
)
print(
    f"TEST ERROR   → Mean: {test_arr.mean():.6f}  |"
    f"  Min: {test_arr.min():.6f}  |  Max: {test_arr.max():.6f}"
)
print(
    f"DIFFERENCE   → Mean: {diff_arr.mean():.6f}  |"
    f"  Min: {diff_arr.min():.6f}  |  Max: {diff_arr.max():.6f}"
)


## testing

prediction = torch.zeros(y_test.shape).cuda()

counter = 0
print(f" TEST SET SHAPE :: {y_test.shape}")

with torch.no_grad():
  for x, y in test_loader:
    x, y = x.cuda(), y.cuda()
    out = model(x).reshape(
        batch_size, dim, dim, strain_channels
    )  # out.shape[batchsize, 31,31, channels]
    prediction[counter * batch_size : (counter * batch_size) + batch_size] = out
    counter += 1


zpred = toNumpy(prediction)[0]
ytest = toNumpy(y_test)[0]
xcor, ycor = getgrid(x_train)  ## numpy arrays
xtest = toNumpy(test_geo)[0]

def r2_score_numpy(actual, predicted):
  ss_res = np.sum((actual - predicted) ** 2)
  ss_tot = np.sum((actual - np.mean(actual)) ** 2)
  return 1 - (ss_res / ss_tot)


index = 48

geometry(xtest, index, pos="vert")
import matplotlib.pyplot as plt
import numpy as np

# Use full prediction and y_test tensors
pred_np = prediction.cpu().numpy()  # [100, 31, 31, 1]
ytest_np = y_test.numpy()  # [100, 31, 31, 1]

# Flatten everything
actual = ytest_np.reshape(-1)
predicted = pred_np.reshape(-1)

# Global R²
r2_global = r2_score_numpy(actual, predicted)
print(f"Global R² (all 100 test samples): {r2_global:.4f}")

# Per-sample R²
r2_per_sample = []
for i in range(pred_np.shape[0]):
  a = ytest_np[i].reshape(-1)
  p = pred_np[i].reshape(-1)
  r2_per_sample.append(r2_score_numpy(a, p))

r2_per_sample = np.array(r2_per_sample)
print(
    f"Mean R²: {r2_per_sample.mean():.4f}  |  "
    f"Min:  {r2_per_sample.min():.4f}  |  "
    f"Max:  {r2_per_sample.max():.4f}"
)

# ── Plots ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1 — R² convergence across test samples
axes[0].plot(
    range(len(r2_per_sample)),
    r2_per_sample,
    color="steelblue",
    lw=1.5,
    marker="o",
    markersize=4,
    label="Per-sample R²",
)
axes[0].axhline(
    y=r2_global, color="red", linestyle="--", lw=1.5, label=f"Global R² = {r2_global:.4f}"
)
axes[0].axhline(y=1.0, color="green", linestyle=":", lw=1.2, label="Perfect R² = 1.0")
axes[0].set_xlabel("Test Sample Index", fontsize=11)
axes[0].set_ylabel("R²", fontsize=11)
axes[0].set_title("R² Convergence Across Test Samples", fontsize=12)
axes[0].set_ylim([max(r2_per_sample.min() - 0.05, 0.0), 1.02])
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2 — Ground Truth vs Prediction scatter
idx = np.random.choice(len(actual), size=min(5000, len(actual)), replace=False)
axes[1].scatter(
    actual[idx],
    predicted[idx],
    alpha=0.3,
    s=4,
    color="steelblue",
    label="Predictions",
)
val_min, val_max = actual.min(), actual.max()
axes[1].plot(
    [val_min, val_max],
    [val_min, val_max],
    color="red",
    lw=2,
    linestyle="--",
    label="Perfect Fit",
)
axes[1].set_xlabel("Ground Truth", fontsize=11)
axes[1].set_ylabel("Predicted", fontsize=11)
axes[1].set_title(f"Ground Truth vs Prediction  (R² = {r2_global:.4f})", fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


index = 48


geometry(xtest, index, pos="vert")


# Replace platter with this simple comparison plot
tt = y_test.numpy()[index, :, :, 0]  # ground truth — shape [31,31]
zz = pred_np[index, :, :, 0]  # prediction   — shape [31,31]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

im0 = axes[0].imshow(tt, cmap="jet")
axes[0].set_title(f"FEM Ground Truth  (Sample {index})")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(zz, cmap="jet")
axes[1].set_title(f"FNO Prediction  (Sample {index})")
plt.colorbar(im1, ax=axes[1])

err = np.abs(tt - zz)
im2 = axes[2].imshow(err, cmap="Reds")
axes[2].set_title(f"Absolute Error  (Sample {index})")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()

# R² for this sample
r2 = r2_score_numpy(tt.reshape(-1), zz.reshape(-1))
print(f"Sample {index} — R²: {r2:.4f}")


import matplotlib.pyplot as plt
import numpy as np


def compute_rfft2_psd(field):
  """Computes power spectral density using rfft2 — same transform

  your FouirerLayer uses internally. No radial averaging,
  because your mode selection isn't radially symmetric.

  field: [256, 256] numpy array
  returns: psd [256, 129] matching rfft2 output shape exactly
  """
  field = field - field.mean()
  F = np.fft.rfft2(field)  # same as torch.fft.rfft2
  psd = np.abs(F) ** 2
  return psd  # shape [256, 129]


def energy_captured_by_modes(psd, modes1, modes2):
  """Replicates EXACTLY which entries your FouirerLayer keeps:

  out_ft[:, :modes1, :modes2]  (low rows)
  out_ft[:, -modes1:, :modes2] (high/negative rows)
  """
  total_energy = psd.sum()

  low_rows = psd[:modes1, :modes2].sum()
  high_rows = psd[-modes1:, :modes2].sum()

  # Avoid double-counting if modes1 large enough that low/high overlap
  if modes1 * 2 > psd.shape[0]:
    # overlapping region — recompute without double count
    captured = psd[:, :modes2].sum()  # all rows, since modes1 covers everything
  else:
    captured = low_rows + high_rows

  pct = 100 * captured / total_energy
  return pct


# ── Run across multiple modes settings, same PSD, no recomputation ──
psd = compute_rfft2_psd(material[0].numpy())  # compute ONCE

modes_to_check = [12, 20, 24, 32, 64, 128]

for m in modes_to_check:
  pct = energy_captured_by_modes(psd, modes1=m, modes2=m)
  print(f"modes1=modes2={m:4d}  →  energy captured = {pct:.2f}%")


def visualize_mode_mask(psd, modes1, modes2):
  """Shows exactly which (frequency-row, frequency-col) pairs are kept"""
  mask = np.zeros_like(psd)
  mask[:modes1, :modes2] = 1
  mask[-modes1:, :modes2] = 1

  fig, axes = plt.subplots(1, 2, figsize=(12, 5))

  im0 = axes[0].imshow(np.log10(psd + 1e-10), cmap="inferno", aspect="auto")
  axes[0].set_title("Log Power Spectral Density")
  plt.colorbar(im0, ax=axes[0])

  im1 = axes[1].imshow(mask, cmap="Greens", aspect="auto")
  axes[1].set_title(f"Captured Region (modes1={modes1}, modes2={modes2})")
  plt.colorbar(im1, ax=axes[1])

  plt.tight_layout()
  plt.show()


visualize_mode_mask(psd, modes1=64, modes2=64)  # your current setting

all_pcts = {m: [] for m in modes_to_check}

for i in range(min(50, material.shape[0])):
  psd_i = compute_rfft2_psd(material[i].numpy())
  for m in modes_to_check:
    all_pcts[m].append(energy_captured_by_modes(psd_i, m, m))

for m in modes_to_check:
  vals = np.array(all_pcts[m])
  print(
      f"modes={m:4d} → mean energy captured = {vals.mean():.2f}%  "
      f"(std={vals.std():.2f}%)"
  )


# ── Compute pointwise error and absolute MSE map ──
error_map = tt - zz
mse_map = error_map ** 2  # Pointwise squared error

# ── Scalar metrics ──
mse = np.mean(mse_map)
rmse = np.sqrt(mse)

# ── Global Relative MSE (Standard FNO Definition) ──
# Sum all squared errors across the whole grid, divided by sum of true strain squared
rel_mse = np.sum(mse_map) / np.sum(tt ** 2)

# ── Normalized Error Map for Visualizing Errors ──
# Divide by max(tt^2) for normalization without any division by small number peaks
rel_mse_map = mse_map / (np.max(tt ** 2) + 1e-10)

print(f"Sample {index} Metrics:")
print(f"  MSE          : {mse:.8f}")
print(f"  RMSE         : {rmse:.6f}")
print(f"  Relative MSE : {rel_mse:.6f} ({rel_mse * 100:.2f}%)")

# ── Plot ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im0 = axes[0].imshow(mse_map, cmap="Reds")
axes[0].set_title(f"MSE Map  (mean={mse:.2e})", fontsize=11)
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(rel_mse_map, cmap="Reds")
axes[1].set_title(f"Normalized Relative Error Map", fontsize=11)
plt.colorbar(im1, ax=axes[1])

plt.suptitle(
    f"Sample {index} — MSE & Relative MSE  |  RMSE={rmse:.6f}",
    fontsize=12,
    fontweight="bold",
)
plt.tight_layout()
plt.show()


# ==========================================================
# [PHYSICS CHECKS] run on the whole test set
# ==========================================================
model.eval()
eps_list, tau_list = [], []
with torch.no_grad():
  for x, y in test_loader:
    model(x.cuda())
    eps_list.append(model.last_eps.cpu().numpy())  # all 3 channels
    tau_list.append(model.last_tau.cpu().numpy())
run_physics_checks(
    np.concatenate(eps_list),
    np.concatenate(tau_list),
    test_geo.numpy(),
    eps_true=y_test.numpy() if STRAIN_CHANNELS == 3 else None,
    E_phase=E_PHASE,
    nu=NU_PHASE,
    plane_stress=PLANE_STRESS,
    shear_engineering=SHEAR_ENGINEERING,
    E_ref=E_REF,
    nu_ref=NU_REF,
)
