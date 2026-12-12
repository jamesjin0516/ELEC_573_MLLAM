# Third-party
import numpy as np
import pytest
import torch
from torch import nn

# First-party
from neural_lam import config as nlconfig
from neural_lam.models import DeterministicARForecaster
from neural_lam.models.step_predictors.base import StepPredictor
from neural_lam.physics import (
    WindAdvectionLoss,
    build_rectilinear_grid_edges,
)
from tests.dummy_datastore import DummyDatastore


def _grid_xy(grid_shape):
    """Create projected coordinates in the datastore's flattened grid order."""
    x = np.arange(grid_shape[0], dtype=np.float32)
    y = np.arange(grid_shape[1], dtype=np.float32) * 1.5
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.stack((xx, yy), axis=-1).reshape(-1, 2)


def test_advection_loss_is_zero_for_linear_flow_forecast():
    """A forecast following the discrete advection tendency has zero loss."""
    grid_shape = (4, 5)
    xy = _grid_xy(grid_shape)
    x, y = xy.T
    wind = np.stack((2 * x + 3 * y, -x + 4 * y), axis=-1)
    wind = torch.tensor(wind, dtype=torch.float32).unsqueeze(0)
    u, v = wind[0].unbind(dim=-1)
    advection = torch.stack((2 * u + 3 * v, -u + 4 * v), dim=-1)
    timestep = 3600.0
    predicted = (wind - timestep * advection.unsqueeze(0)).requires_grad_()
    loss_fn = WindAdvectionLoss(
        xy=xy,
        grid_shape=grid_shape,
        timestep_seconds=timestep,
        acceleration_scale=torch.ones(2),
    )

    loss = loss_fn(
        predicted_wind=predicted,
        current_wind=wind,
        interior_mask=torch.ones(wind.shape[-2], dtype=torch.bool),
    )

    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-6, rtol=0)
    loss.backward()
    assert predicted.grad is not None
    assert torch.isfinite(predicted.grad).all()


def test_advection_loss_excludes_masked_nodes():
    """Errors at masked boundary nodes do not contribute to the objective."""
    grid_shape = (4, 4)
    xy = _grid_xy(grid_shape)
    current = torch.zeros((1, len(xy), 2))
    predicted = torch.zeros_like(current)
    interior = torch.ones(len(xy), dtype=torch.bool)
    interior[0] = False
    predicted[:, 0] = 100
    loss_fn = WindAdvectionLoss(
        xy=xy,
        grid_shape=grid_shape,
        timestep_seconds=3600.0,
        acceleration_scale=torch.ones(2),
    )

    loss = loss_fn(predicted, current, interior)

    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_grid_edges_reject_one_dimensional_stencils():
    """The two-dimensional advection operator needs two independent axes."""
    xy = _grid_xy((1, 4))

    with pytest.raises(ValueError, match="non-collinear"):
        build_rectilinear_grid_edges(xy, (1, 4))


def test_advection_loss_backpropagates_nonzero_residual():
    """A nonzero physics residual provides a finite forecast gradient."""
    grid_shape = (3, 3)
    xy = _grid_xy(grid_shape)
    current = torch.zeros((1, len(xy), 2))
    predicted = torch.ones_like(current, requires_grad=True)
    loss_fn = WindAdvectionLoss(
        xy=xy,
        grid_shape=grid_shape,
        timestep_seconds=3600.0,
        acceleration_scale=torch.ones(2),
    )

    loss = loss_fn(
        predicted,
        current,
        torch.ones(len(xy), dtype=torch.bool),
    )
    loss.backward()

    assert loss.item() > 0
    assert predicted.grad is not None
    assert torch.isfinite(predicted.grad).all()
    assert torch.count_nonzero(predicted.grad) > 0


class _OffsetPredictor(StepPredictor):
    """Simple differentiable predictor for forecaster integration tests."""

    def __init__(self, datastore):
        super().__init__(datastore)
        self.offset = nn.Parameter(torch.tensor(0.1))

    def forward(self, prev_state, prev_prev_state, forcing):
        return prev_state + self.offset, None


def test_deterministic_forecaster_adds_configured_wind_loss(monkeypatch):
    """The configured wind loss joins the training objective and backprop."""
    datastore = DummyDatastore(n_grid_points=100, n_timesteps=8)
    state_names = ["u10", "v10", "state_feat_2", "state_feat_3", "state_feat_4"]
    datastore.ds = datastore.ds.assign_coords(state_feature=state_names)
    datastore.ds["state_feature_units"] = (
        "state_feature",
        ["m s**-1", "m s**-1", "-", "-", "-"],
    )
    get_standardization_dataarray = datastore.get_standardization_dataarray

    def get_nontrivial_standardization(category):
        standardization = get_standardization_dataarray(category)
        if category == "state":
            standardization["state_mean"].values[:] = [10, 20, 0, 0, 0]
            standardization["state_std"].values[:] = [2, 3, 1, 1, 1]
        return standardization

    monkeypatch.setattr(
        datastore,
        "get_standardization_dataarray",
        get_nontrivial_standardization,
    )
    config = nlconfig.NeuralLAMConfig(
        datastores={
            "main": nlconfig.DatastoreSelection(
                kind=datastore.SHORT_NAME, config_path=""
            )
        },
        training=nlconfig.TrainingConfig(
            wind_advection_loss=nlconfig.WindAdvectionLossConfig(weight=0.5)
        ),
    )
    forecaster = DeterministicARForecaster(
        _OffsetPredictor(datastore), datastore, config=config, loss="mse"
    )
    num_nodes = datastore.num_grid_points
    physical_wind = forecaster._wind_in_physical_units(
        torch.zeros((1, num_nodes, 5))
    )
    torch.testing.assert_close(
        physical_wind, torch.tensor([[[10.0, 20.0]]]).expand(1, num_nodes, 2)
    )
    init_states = torch.zeros((1, 2, num_nodes, 5))
    target_states = torch.zeros((1, 1, num_nodes, 5))
    forcing = torch.empty((1, 1, num_nodes, 0))
    interior = torch.ones(num_nodes, dtype=torch.bool)

    loss, components = forecaster.compute_training_loss(
        init_states, forcing, target_states, interior
    )
    loss.backward()

    assert components["wind_advection_loss"].item() > 0
    assert forecaster.predictor.offset.grad is not None
    assert torch.isfinite(forecaster.predictor.offset.grad)
