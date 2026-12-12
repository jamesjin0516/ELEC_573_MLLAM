"""Physics-inspired losses for gridded forecasts."""

# Standard library
import math

# Third-party
import numpy as np
import torch
from torch import nn


def build_rectilinear_grid_edges(
    xy: np.ndarray, grid_shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build directed nearest-neighbour edges and least-squares gradient weights.

    Parameters
    ----------
    xy : np.ndarray
        Shape ``(num_grid_nodes, 2)``. Projected x/y coordinates in metres,
        ordered consistently with the flattened rectilinear grid.
    grid_shape : tuple of int
        Rectilinear grid dimensions ``(grid_size_x, grid_size_y)``.

    Returns
    -------
    edge_index : torch.Tensor
        Shape ``(2, num_edges)``. Directed source and target grid-node indices.
    gradient_weights : torch.Tensor
        Shape ``(num_edges, 2)``. Per-edge x/y coefficients for local
        least-squares gradient estimates.

    Raises
    ------
    ValueError
        If coordinates are invalid, duplicated, or do not provide a
        two-dimensional local stencil at every node.
    """
    grid_size_x, grid_size_y = grid_shape
    if grid_size_x < 1 or grid_size_y < 1:
        raise ValueError(f"Grid dimensions must be positive, got {grid_shape}.")
    num_grid_nodes = grid_size_x * grid_size_y
    if xy.shape != (num_grid_nodes, 2) or not np.isfinite(xy).all():
        raise ValueError(
            "Expected finite xy coordinates with shape "
            f"({num_grid_nodes}, 2), got {xy.shape}."
        )

    grid = np.arange(num_grid_nodes).reshape(grid_shape)
    source_parts = []
    target_parts = []
    if grid_size_x > 1:
        source_parts.extend((grid[:-1, :].ravel(), grid[1:, :].ravel()))
        target_parts.extend((grid[1:, :].ravel(), grid[:-1, :].ravel()))
    if grid_size_y > 1:
        source_parts.extend((grid[:, :-1].ravel(), grid[:, 1:].ravel()))
        target_parts.extend((grid[:, 1:].ravel(), grid[:, :-1].ravel()))

    source = np.concatenate(source_parts)
    target = np.concatenate(target_parts)
    edge_vectors = np.asarray(xy[target] - xy[source], dtype=np.float64)
    if np.any(np.linalg.norm(edge_vectors, axis=1) == 0):
        raise ValueError("Grid-neighbour edges must have non-zero length.")

    dx, dy = edge_vectors.T
    gram_xx = np.bincount(source, weights=dx**2, minlength=num_grid_nodes)
    gram_xy = np.bincount(source, weights=dx * dy, minlength=num_grid_nodes)
    gram_yy = np.bincount(source, weights=dy**2, minlength=num_grid_nodes)
    determinant = gram_xx * gram_yy - gram_xy**2
    rank_tolerance = np.finfo(np.float64).eps * (
        gram_xx + gram_yy
    ) ** 2
    if np.any(determinant <= rank_tolerance):
        raise ValueError(
            "Each grid node needs at least two non-collinear neighbours "
            "to estimate a 2D wind gradient."
        )

    source_gram_xx = gram_xx[source]
    source_gram_xy = gram_xy[source]
    source_gram_yy = gram_yy[source]
    source_determinant = determinant[source]
    gradient_weights = np.stack(
        (
            (source_gram_yy * dx - source_gram_xy * dy)
            / source_determinant,
            (source_gram_xx * dy - source_gram_xy * dx)
            / source_determinant,
        ),
        axis=-1,
    ).astype(np.float32)

    edge_index = torch.tensor(
        np.stack((source, target)), dtype=torch.long
    )
    return edge_index, torch.tensor(gradient_weights, dtype=torch.float32)


class WindAdvectionLoss(nn.Module):
    """Penalize departures from pressure-free horizontal wind advection."""

    def __init__(
        self,
        xy: np.ndarray,
        grid_shape: tuple[int, int],
        timestep_seconds: float,
        acceleration_scale: torch.Tensor,
    ) -> None:
        """
        Initialize the physical grid stencil and normalization.

        Parameters
        ----------
        xy : np.ndarray
            Shape ``(num_grid_nodes, 2)``. Projected coordinates in metres.
        grid_shape : tuple of int
            Rectilinear grid dimensions ``(grid_size_x, grid_size_y)``.
        timestep_seconds : float
            Positive time between consecutive states, in seconds.
        acceleration_scale : torch.Tensor
            Positive scale for each wind component, in ``m s**-2``.
            Shape ``(2,)`` or ``(num_grid_nodes, 2)``.

        Raises
        ------
        ValueError
            If the timestep or acceleration scale is invalid.
        """
        super().__init__()
        if not math.isfinite(timestep_seconds) or timestep_seconds <= 0:
            raise ValueError(
                "timestep_seconds must be finite and positive, got "
                f"{timestep_seconds}."
            )
        if not torch.isfinite(acceleration_scale).all() or (
            acceleration_scale <= 0
        ).any():
            raise ValueError("acceleration_scale must be finite and positive.")

        edge_index, gradient_weights = build_rectilinear_grid_edges(
            xy=xy, grid_shape=grid_shape
        )
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.register_buffer(
            "gradient_weights", gradient_weights, persistent=False
        )
        self.register_buffer(
            "acceleration_scale", acceleration_scale, persistent=False
        )
        self.timestep_seconds = timestep_seconds

    def forward(
        self,
        predicted_wind: torch.Tensor,
        current_wind: torch.Tensor,
        interior_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the normalized advection residual loss for a forecast step.

        Parameters
        ----------
        predicted_wind : torch.Tensor
            Shape ``(..., num_grid_nodes, 2)``. Forecast horizontal u/v wind
            components in ``m s**-1``.
        current_wind : torch.Tensor
            Shape ``(..., num_grid_nodes, 2)``. Horizontal u/v wind at the
            preceding step in ``m s**-1``.
        interior_mask : torch.Tensor
            Shape ``(num_grid_nodes,)``, boolean. Nodes included in the loss.

        Returns
        -------
        torch.Tensor
            Scalar mean squared dimensionless residual.

        Raises
        ------
        ValueError
            If tensor shapes do not match the grid or no nodes are selected.
        """
        if predicted_wind.shape != current_wind.shape:
            raise ValueError(
                "predicted_wind and current_wind must have matching shapes, "
                f"got {predicted_wind.shape} and {current_wind.shape}."
            )
        if predicted_wind.shape[-1] != 2:
            raise ValueError(
                "Wind tensors must contain exactly two components (u, v)."
            )
        if self.acceleration_scale.ndim == 2 and (
            predicted_wind.shape[-2] != self.acceleration_scale.shape[-2]
        ):
            raise ValueError(
                "Wind tensors do not match the grid size represented by "
                "acceleration_scale."
            )
        if interior_mask.ndim != 1 or interior_mask.shape[0] != (
            predicted_wind.shape[-2]
        ):
            raise ValueError(
                "interior_mask must have shape "
                f"({predicted_wind.shape[-2]},), got {interior_mask.shape}."
            )
        if not interior_mask.any():
            raise ValueError("interior_mask must select at least one node.")

        edge_source, edge_target = self.edge_index
        edge_delta_wind = (
            current_wind.index_select(-2, edge_target)
            - current_wind.index_select(-2, edge_source)
        )
        edge_gradient = edge_delta_wind.unsqueeze(-1) * (
            self.gradient_weights.to(dtype=current_wind.dtype).unsqueeze(-2)
        )
        leading_shape = current_wind.shape[:-2]
        num_grid_nodes = current_wind.shape[-2]
        gradient = current_wind.new_zeros(
            (*leading_shape, num_grid_nodes, 2, 2)
        )
        gradient = gradient.index_add(
            -3, edge_source, edge_gradient
        )
        advection = torch.einsum("...ni,...nki->...nk", current_wind, gradient)
        residual = (
            (predicted_wind - current_wind) / self.timestep_seconds
            + advection
        )
        normalized_residual = residual / self.acceleration_scale.to(
            dtype=residual.dtype
        )
        return normalized_residual[..., interior_mask, :].square().mean()
