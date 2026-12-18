"""Full-rank continuous-time RNN and BPTT training utilities.

This module implements a discrete-time Euler approximation of a continuous-time
full-rank recurrent neural network (``FullRankRNN``) along with masked
mean-squared-error loss, decision accuracy evaluation, and Backpropagation
Through Time (BPTT) training utilities using PyTorch.

Reference
Dr. Adrian Valente's Github 
https://github.com/adrian-valente/populations_paper_code
"""

from __future__ import annotations

from math import sqrt
import random
import time
from typing import Optional, Tuple, Union
import warnings

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "FullRankRNN",
    "accuracy_general",
    "loss_mse",
    "train",
]

_GRADIENT_MASK_ATTRS: Tuple[str, ...] = (
    "m",
    "n",
    "wi",
    "wo",
    "unitn",
    "unitm",
    "unitwi",
)


# =============================================================================
# Loss and Evaluation Metrics
# =============================================================================


def loss_mse(
    output: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute the trial-normalized masked mean squared error (MSE) loss.

    For each trial, squared errors are averaged across output dimensions,
    summed over active (masked) time steps, normalized by the number of active
    time steps in that trial, and finally averaged across trials.

    Parameters
    ----------
    output : torch.Tensor
        Network output tensor of shape ``(num_trials, num_timesteps, output_dim)``.
    target : torch.Tensor
        Target output tensor of shape ``(num_trials, num_timesteps, output_dim)``.
    mask : torch.Tensor
        Temporal mask tensor of shape ``(num_trials, num_timesteps, 1)``.

    Returns
    -------
    torch.Tensor
        Scalar tensor containing the mean masked MSE loss across trials.
    """
    # Compute squared error for each (trial, timestep), averaged across outputs
    loss_tensor = (mask * (target - output)).pow(2).mean(dim=-1)
    # Normalize each trial by its total mask weight to account for variable lengths
    loss_by_trial = loss_tensor.sum(dim=-1) / mask[:, :, 0].sum(dim=-1)
    return loss_by_trial.mean()


def accuracy_general(
    output: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute binary sign-agreement decision accuracy on non-zero target trials.

    Parameters
    ----------
    output : torch.Tensor
        Network output tensor of shape ``(num_trials, num_timesteps, output_dim)``.
    targets : torch.Tensor
        Target tensor of shape ``(num_trials, num_timesteps, output_dim)``.
    mask : torch.Tensor
        Temporal mask tensor of shape ``(num_trials, num_timesteps, 1)``.

    Returns
    -------
    torch.Tensor
        Scalar float32 tensor with the fraction of correctly classified trials.
    """
    good_trials = (targets != 0).any(dim=1).squeeze()
    target_decisions = torch.sign(
        (targets[good_trials, :, :] * mask[good_trials, :, :]).mean(dim=1).squeeze()
    )
    decisions = torch.sign(
        (output[good_trials, :, :] * mask[good_trials, :, :]).mean(dim=1).squeeze()
    )
    return (target_decisions == decisions).type(torch.float32).mean()


# =============================================================================
# Training Utilities
# =============================================================================


def _resolve_device(use_cuda: bool) -> torch.device:
    """Resolve the computation device, warning if CUDA is unavailable."""
    if not use_cuda:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        warnings.warn(
            "CUDA was requested but is not available on this machine; "
            "falling back to CPU.",
            RuntimeWarning,
            stacklevel=3,
        )
        return torch.device("cpu")
    return torch.device("cuda")


def _apply_gradient_masks(net: nn.Module) -> None:
    """Apply element-wise gradient masks for constrained low-rank networks."""
    for attr in _GRADIENT_MASK_ATTRS:
        param = getattr(net, attr)
        grad_mask = getattr(net, f"{attr}_mask")
        param.grad = param.grad * grad_mask


def train(
    net: nn.Module,
    _input: torch.Tensor,
    _target: torch.Tensor,
    _mask: torch.Tensor,
    n_epochs: int,
    lr: float = 1e-2,
    batch_size: int = 32,
    plot_learning_curve: bool = False,
    plot_gradient: bool = False,
    mask_gradients: bool = False,
    clip_gradient: Optional[float] = None,
    early_stop: Optional[float] = None,
    keep_best: bool = False,
    cuda: bool = False,
    resample: bool = False,
    verbose: bool = True,
) -> None:
    """Train a recurrent neural network via BPTT with the Adam optimizer.

    Parameters
    ----------
    net : nn.Module
        Recurrent network module to train in place.
    _input : torch.Tensor
        Input tensor of shape ``(num_trials, num_timesteps, input_dim)``.
    _target : torch.Tensor
        Target tensor of shape ``(num_trials, num_timesteps, output_dim)``.
    _mask : torch.Tensor
        Temporal mask tensor of shape ``(num_trials, num_timesteps, 1)``.
    n_epochs : int
        Number of training epochs.
    lr : float, default=1e-2
        Learning rate for the Adam optimizer.
    batch_size : int, default=32
        Number of trials sampled without replacement per mini-batch.
    plot_learning_curve : bool, default=False
        If ``True``, display a plot of the per-iteration training loss after
        training completes.
    plot_gradient : bool, default=False
        If ``True``, record and plot the L2 norm of gradients across iterations.
    mask_gradients : bool, default=False
        If ``True``, apply parameter gradient masks (intended for reduced
        ``SupportLowRankRNN_withMask`` models).
    clip_gradient : float or None, default=None
        If not ``None``, clip the global gradient L2 norm to this threshold.
    early_stop : float or None, default=None
        If not ``None``, stop training early once the epoch mean loss drops
        strictly below this threshold.
    keep_best : bool, default=False
        If ``True``, retain the model state with the lowest epoch mean loss
        observed during training. Requires ``net.clone()`` to be implemented.
    cuda : bool, default=False
        If ``True``, train on GPU when CUDA is available.
    resample : bool, default=False
        If ``True``, call ``net.resample_basis()`` after each optimizer step
        (intended for ``SupportLowRankRNN`` models).
    verbose : bool, default=True
        If ``True``, print training progress per epoch to standard output.

    Raises
    ------
    ValueError
        If ``batch_size`` is non-positive or exceeds the number of trials.
    """
    num_examples = _input.shape[0]
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if batch_size > num_examples:
        raise ValueError(
            f"batch_size ({batch_size}) cannot exceed the number of examples "
            f"({num_examples})."
        )

    if verbose:
        print("Training...")

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    all_losses: list[float] = []
    gradient_norms: list[float] = []

    # Device placement
    device = _resolve_device(cuda)
    net.to(device=device)
    inputs = _input.to(device=device)
    targets = _target.to(device=device)
    masks = _mask.to(device=device)

    # Evaluate initial loss and initialize best-model tracking
    best_net: Optional[nn.Module] = None
    best_loss: float = float("inf")
    with torch.no_grad():
        initial_loss = loss_mse(net(inputs), targets, masks)
        if verbose:
            print(f"initial loss: {initial_loss.item():.3f}")
        if keep_best:
            best_net = net.clone()
            best_loss = initial_loss.item()

    num_batches = num_examples // batch_size

    # Main training loop
    for epoch in range(n_epochs):
        epoch_start = time.perf_counter()
        epoch_losses: list[float] = []

        for _ in range(num_batches):
            optimizer.zero_grad()
            batch_idx = random.sample(range(num_examples), batch_size)
            batch = inputs[batch_idx]
            output = net(batch)
            loss = loss_mse(output, targets[batch_idx], masks[batch_idx])

            loss_val = loss.item()
            epoch_losses.append(loss_val)
            all_losses.append(loss_val)

            loss.backward()

            if mask_gradients:
                _apply_gradient_masks(net)

            if clip_gradient is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip_gradient)

            if plot_gradient:
                grad_norm_sq = sum(
                    (param.grad.detach() ** 2).sum().item()
                    for param in net.parameters()
                    if param.requires_grad and param.grad is not None
                )
                gradient_norms.append(sqrt(grad_norm_sq))

            optimizer.step()

            # Detach tensors to release computation graph references promptly
            loss.detach_()
            output.detach_()

            if resample:
                net.resample_basis()

        epoch_loss = float(np.mean(epoch_losses))
        elapsed = time.perf_counter() - epoch_start
        is_best = keep_best and epoch_loss < best_loss

        if is_best:
            best_net = net.clone()
            best_loss = epoch_loss

        if verbose:
            best_marker = " *" if is_best else ""
            print(
                f"epoch {epoch:d}:  loss={epoch_loss:.3f}  "
                f"(took {elapsed:.2f} s){best_marker}"
            )

        if early_stop is not None and epoch_loss < early_stop:
            break

    if plot_learning_curve or plot_gradient:
        import matplotlib.pyplot as plt

        if plot_learning_curve:
            _, ax = plt.subplots()
            ax.plot(all_losses)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("MSE loss")
            ax.set_title("Learning curve")
            plt.show()

        if plot_gradient:
            _, ax = plt.subplots()
            ax.plot(gradient_norms)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Gradient L2 norm")
            ax.set_title("Gradient norm")
            plt.show()

    if keep_best and best_net is not None:
        net.load_state_dict(best_net.state_dict())


# =============================================================================
# Network Architecture
# =============================================================================


class FullRankRNN(nn.Module):
    """Continuous-time full-rank recurrent neural network with tanh nonlinearity.

    Parameters
    ----------
    input_size : int
        Dimensionality of the input signal.
    hidden_size : int
        Number of recurrent units :math:`N`.
    output_size : int
        Dimensionality of the readout signal.
    noise_std : float
        Standard deviation :math:`\\sigma` of the additive Gaussian hidden-state
        noise injected at each time step.
    alpha : float, default=0.2
        Discretization ratio :math:`\\Delta t / \\tau`.
    rho : float, default=1
        Gain scaling for Gaussian initialization of recurrent weights
        (:math:`\\mathcal{N}(0, \\rho^2 / N)`).
    train_wi : bool, default=False
        If ``True``, optimize input weights ``wi`` and freeze input scaling
        ``si``; if ``False``, freeze ``wi`` and optimize ``si``.
    train_wo : bool, default=False
        If ``True``, optimize readout weights ``wo`` and freeze output scaling
        ``so``; if ``False``, freeze ``wo`` and optimize ``so``.
    train_wrec : bool, default=True
        If ``True``, optimize the recurrent weight matrix ``wrec``.
    train_h0 : bool, default=False
        If ``True``, optimize the initial hidden state ``h0``.
    wi_init : torch.Tensor or None, default=None
        Optional initial tensor for ``wi`` of shape ``(input_size, hidden_size)``.
    wo_init : torch.Tensor or None, default=None
        Optional initial tensor for ``wo`` of shape ``(hidden_size, output_size)``.
    wrec_init : torch.Tensor or None, default=None
        Optional initial tensor for ``wrec`` of shape ``(hidden_size, hidden_size)``.
    si_init : torch.Tensor or None, default=None
        Optional initial input scaling tensor of shape ``(input_size,)``.
    so_init : torch.Tensor or None, default=None
        Optional initial output scaling tensor of shape ``(output_size,)``.

    Raises
    ------
    ValueError
        If any layer dimension is non-positive or ``noise_std`` is negative.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        noise_std: float,
        alpha: float = 0.2,
        rho: float = 1,
        train_wi: bool = False,
        train_wo: bool = False,
        train_wrec: bool = True,
        train_h0: bool = False,
        wi_init: Optional[torch.Tensor] = None,
        wo_init: Optional[torch.Tensor] = None,
        wrec_init: Optional[torch.Tensor] = None,
        si_init: Optional[torch.Tensor] = None,
        so_init: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()

        if input_size <= 0 or hidden_size <= 0 or output_size <= 0:
            raise ValueError(
                "Layer sizes must be positive integers; got "
                f"input_size={input_size}, hidden_size={hidden_size}, "
                f"output_size={output_size}."
            )
        if noise_std < 0:
            raise ValueError(f"noise_std must be non-negative, got {noise_std}.")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.non_linearity = torch.tanh

        # Define learnable / fixed parameters
        self.wi = nn.Parameter(torch.empty(input_size, hidden_size))
        self.si = nn.Parameter(torch.empty(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False

        self.wrec = nn.Parameter(torch.empty(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False

        self.wo = nn.Parameter(torch.empty(hidden_size, output_size))
        self.so = nn.Parameter(torch.empty(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False

        self.h0 = nn.Parameter(torch.empty(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters (preserving exact RNG draw order: wi -> wrec -> wo)
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)

            if si_init is None:
                self.si.fill_(1.0)
            else:
                self.si.copy_(si_init)

            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)

            if wo_init is None:
                self.wo.normal_(std=1.0 / hidden_size)
            else:
                self.wo.copy_(wo_init)

            if so_init is None:
                self.so.fill_(1.0)
            else:
                self.so.copy_(so_init)

            self.h0.zero_()

        self.wi_full: torch.Tensor
        self.wo_full: torch.Tensor
        self._define_proxy_parameters()

    def _define_proxy_parameters(self) -> None:
        """Compute effective input and readout weights scaled by ``si`` and ``so``."""
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(
        self,
        input: torch.Tensor,
        return_dynamics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Simulate the RNN forward in time for a batch of input sequences.

        Parameters
        ----------
        input : torch.Tensor
            Input sequence tensor of shape
            ``(batch_size, seq_len, input_size)``. All three dimensions must be
            present even when any dimension has size 1.
        return_dynamics : bool, default=False
            If ``True``, also return the hidden-state trajectories ``h(t)``.

        Returns
        -------
        output : torch.Tensor
            Readout tensor of shape ``(batch_size, seq_len, output_size)``.
        trajectories : torch.Tensor, optional
            Hidden-state tensor of shape ``(batch_size, seq_len, hidden_size)``,
            returned only when ``return_dynamics=True``.

        Raises
        ------
        ValueError
            If ``input`` is not a 3D tensor.
        """
        if input.ndim != 3:
            raise ValueError(
                "Expected a 3D input tensor of shape "
                f"(batch_size, seq_len, input_size), got {input.ndim}D tensor "
                f"with shape {tuple(input.shape)}."
            )

        batch_size, seq_len = input.shape[0], input.shape[1]
        device = self.wrec.device
        dtype = self.wrec.dtype

        h = self.h0
        r = self.non_linearity(h)
        self._define_proxy_parameters()

        noise = torch.randn(
            batch_size, seq_len, self.hidden_size, device=device, dtype=dtype
        )
        output = torch.zeros(
            batch_size, seq_len, self.output_size, device=device, dtype=dtype
        )
        trajectories: Optional[torch.Tensor] = None
        if return_dynamics:
            trajectories = torch.zeros(
                batch_size, seq_len, self.hidden_size, device=device, dtype=dtype
            )

        # Forward Euler simulation loop
        for t in range(seq_len):
            h = (
                h
                + self.noise_std * noise[:, t, :]
                + self.alpha
                * (
                    -h
                    + r.matmul(self.wrec.t())
                    + input[:, t, :].matmul(self.wi_full)
                )
            )
            r = self.non_linearity(h)
            output[:, t, :] = r.matmul(self.wo_full)
            if trajectories is not None:
                trajectories[:, t, :] = h

        if trajectories is not None:
            return output, trajectories
        return output

    def clone(self) -> FullRankRNN:
        """Return a deep copy of this network with identical weights and settings.

        Returns
        -------
        FullRankRNN
            Independent copy of the network residing on the same device and dtype.
        """
        new_net = FullRankRNN(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
            noise_std=self.noise_std,
            alpha=self.alpha,
            rho=self.rho,
            train_wi=self.train_wi,
            train_wo=self.train_wo,
            train_wrec=self.train_wrec,
            train_h0=self.train_h0,
            wi_init=self.wi.detach(),
            wo_init=self.wo.detach(),
            wrec_init=self.wrec.detach(),
            si_init=self.si.detach(),
            so_init=self.so.detach(),
        )
        with torch.no_grad():
            new_net.h0.copy_(self.h0)
        new_net = new_net.to(device=self.wrec.device, dtype=self.wrec.dtype)
        new_net._define_proxy_parameters()
        return new_net

    def extra_repr(self) -> str:
        """Return a concise string summary of key network hyperparameters."""
        return (
            f"input_size={self.input_size}, hidden_size={self.hidden_size}, "
            f"output_size={self.output_size}, noise_std={self.noise_std}, "
            f"alpha={self.alpha}, rho={self.rho}, train_wi={self.train_wi}, "
            f"train_wo={self.train_wo}, train_wrec={self.train_wrec}, "
            f"train_h0={self.train_h0}"
        )