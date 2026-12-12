"""Forecasters trained by scoring a single deterministic forecast."""

# Standard library

# Third-party
import torch

# Local
from ... import metrics
from ...config import NeuralLAMConfig, WindAdvectionLossConfig
from ...datastore import BaseDatastore
from ...loss_weighting import get_per_var_std
from ...physics import WindAdvectionLoss
from ..step_predictors.base import StepPredictor
from .autoregressive import unroll_forecast
from .base import BaseForecaster


class BaseDeterministicForecaster(BaseForecaster):
    """
    Forecaster whose ``forward`` is deterministic, trained by scoring it.

    Repeating a call returns the same forecast, so one call is the whole
    forecast; contrast ``BaseProbabilisticForecaster``, which samples a fresh
    one each call. How that forecast is produced stays open, ``forward``
    being inherited abstract; see ``DeterministicARForecaster`` for the
    auto-regressive one. ``compute_training_loss`` produces one forecast
    and scores it with ``self.loss``, and ``compute_loss_from_forecast``
    applies the same scoring rule to an already-produced forecast for
    reporting.
    """

    per_var_std: torch.Tensor | None
    wind_advection_loss: WindAdvectionLoss | None

    def __init__(
        self,
        datastore: BaseDatastore,
        config: NeuralLAMConfig | None = None,
        loss: str = "wmse",
    ) -> None:
        """
        Set up the scoring rule and the constant ``pred_std`` fallback.

        Parameters
        ----------
        datastore : BaseDatastore
            The datastore providing the state standardization statistics
            used to compute ``per_var_std``.
        config : NeuralLAMConfig or None, optional
            Configuration used to compute the constant per-variable std
            substituted for ``pred_std`` when the forecast carries no std of
            its own. Needed only when ``loss`` is a scoring rule that uses a
            std; without it in that case ``compute_loss_from_forecast`` and
            ``compute_training_loss`` raise ``ValueError`` via
            ``_resolve_pred_std``. Forecasters used purely for inference can
            always omit it. Default ``None``.
        loss : str, optional
            The scoring rule (from ``neural_lam.metrics``) applied by
            ``compute_training_loss``, stored as ``self.loss``. Default
            ``"wmse"``.
        """
        super().__init__(datastore=datastore)
        self.loss = metrics.get_metric(loss)

        # Whether the fallback is needed is settled per call in
        # _resolve_pred_std
        per_var_std = (
            get_per_var_std(config=config, datastore=datastore)
            if config is not None
            else None
        )
        self.register_buffer("per_var_std", per_var_std, persistent=False)
        self.wind_advection_weight = (
            config.training.wind_advection_loss.weight
            if config is not None
            else 0.0
        )
        self.register_buffer("wind_state_indices", None, persistent=False)
        self.register_buffer("wind_state_mean", None, persistent=False)
        self.register_buffer("wind_state_std", None, persistent=False)
        self.wind_advection_loss = None
        if self.wind_advection_weight > 0:
            if config is None:
                raise ValueError(
                    "Wind-advection loss requires a NeuralLAMConfig."
                )
            self._initialize_wind_advection_loss(
                config.training.wind_advection_loss
            )

    def _initialize_wind_advection_loss(
        self, loss_config: WindAdvectionLossConfig
    ) -> None:
        """
        Initialize wind metadata, physical-unit conversion and grid geometry.

        Parameters
        ----------
        loss_config : WindAdvectionLossConfig
            Configuration selecting the loss weight and wind feature names.

        Raises
        ------
        ValueError
            If the datastore lacks the configured variables, compatible units,
            standardization statistics, or a two-dimensional rectilinear grid.
        """
        wind_names = [loss_config.u_variable, loss_config.v_variable]
        if wind_names[0] == wind_names[1]:
            raise ValueError(
                "Wind-advection loss requires distinct u and v variables."
            )
        state_names = self.datastore.get_vars_names(category="state")
        missing_names = set(wind_names) - set(state_names)
        if missing_names:
            raise ValueError(
                "Wind-advection loss variables are missing from state "
                f"features: {sorted(missing_names)}."
            )

        state_units = self.datastore.get_vars_units(category="state")
        supported_wind_units = {"ms**-1", "ms-1", "m/s"}
        wind_units = [
            state_units[state_names.index(name)]
            .lower()
            .replace(" ", "")
            .replace("^", "")
            for name in wind_names
        ]
        if any(unit not in supported_wind_units for unit in wind_units):
            raise ValueError(
                "Wind-advection loss requires u and v in metres per second; "
                f"got units {wind_units}."
            )

        standardization = self.datastore.get_standardization_dataarray(
            category="state"
        )
        selected_mean_da = standardization.state_mean.sel(
            state_feature=wind_names
        )
        selected_std_da = standardization.state_std.sel(
            state_feature=wind_names
        )
        if any(
            dimension not in {"grid_index", "state_feature"}
            for dimension in selected_mean_da.dims
        ) or any(
            dimension not in {"grid_index", "state_feature"}
            for dimension in selected_std_da.dims
        ):
            raise ValueError(
                "Wind-advection loss only supports global or per-grid state "
                "standardization statistics."
            )
        stat_dims = (
            ("grid_index", "state_feature")
            if "grid_index" in selected_mean_da.dims
            else ("state_feature",)
        )
        selected_mean = selected_mean_da.transpose(*stat_dims).values
        selected_std = selected_std_da.transpose(*stat_dims).values
        selected_diff_std = (
            standardization.state_diff_std_standardized.sel(
                state_feature=wind_names
            )
            .transpose(*stat_dims)
            .values
            * selected_std
        )
        if selected_mean.ndim not in {1, 2} or (
            selected_std.shape != selected_mean.shape
        ):
            raise ValueError(
                "Wind-advection loss supports state statistics shaped as "
                "(state_feature,) or (grid_index, state_feature)."
            )
        if selected_diff_std.shape != selected_mean.shape:
            raise ValueError(
                "Wind-advection loss requires one-step difference statistics "
                "matching the state mean/std shape."
            )
        if not torch.isfinite(torch.as_tensor(selected_mean)).all() or (
            not torch.isfinite(torch.as_tensor(selected_std)).all()
        ) or (torch.as_tensor(selected_std) <= 0).any():
            raise ValueError(
                "Wind-advection loss requires finite state means and positive "
                "finite state standard deviations."
            )

        timestep_seconds = self.datastore.step_length.total_seconds()
        acceleration_scale = torch.as_tensor(
            selected_diff_std / timestep_seconds, dtype=torch.float32
        )
        if not self.datastore.is_on_rectilinear_grid:
            raise ValueError(
                "Wind-advection loss requires a two-dimensional rectilinear "
                "grid to construct physical neighbours."
            )
        grid_shape = self.datastore.rectilinear_grid_shape
        if grid_shape.x < 2 or grid_shape.y < 2:
            raise ValueError(
                "Wind-advection loss requires at least two grid points on "
                "each spatial axis."
            )
        if selected_mean.ndim == 2 and selected_mean.shape[0] != (
            grid_shape.x * grid_shape.y
        ):
            raise ValueError(
                "Per-grid wind statistics do not match the datastore grid."
            )

        self.wind_state_indices = torch.tensor(
            [state_names.index(name) for name in wind_names],
            dtype=torch.long,
        )
        self.wind_state_mean = torch.as_tensor(
            selected_mean, dtype=torch.float32
        )
        self.wind_state_std = torch.as_tensor(selected_std, dtype=torch.float32)
        self.wind_advection_loss = WindAdvectionLoss(
            xy=self.datastore.get_xy(category="state", stacked=True),
            grid_shape=(grid_shape.x, grid_shape.y),
            timestep_seconds=timestep_seconds,
            acceleration_scale=acceleration_scale,
        )

    def _wind_in_physical_units(self, state: torch.Tensor) -> torch.Tensor:
        """
        Extract the configured wind variables and undo state standardization.

        Parameters
        ----------
        state : torch.Tensor
            Shape ``(..., num_grid_nodes, num_state_vars)``. Standardized state.

        Returns
        -------
        torch.Tensor
            Shape ``(..., num_grid_nodes, 2)``. Physical u/v wind in m/s.

        Raises
        ------
        RuntimeError
            If wind-advection loss is disabled.
        """
        if self.wind_state_indices is None or self.wind_state_mean is None or (
            self.wind_state_std is None
        ):
            raise RuntimeError(
                "Wind physical-unit conversion requested while "
                "wind-advection loss is disabled."
            )
        wind_standardized = state.index_select(-1, self.wind_state_indices)
        return wind_standardized * self.wind_state_std + self.wind_state_mean

    def compute_training_loss(
        self,
        init_states: torch.Tensor,
        forcing_features: torch.Tensor,
        target_states: torch.Tensor,
        interior_mask_bool: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Score a single forecast with ``self.loss``.

        Produces one forecast over every predicted step, scores it against
        the target states on interior nodes and averages over batch and
        time. Callers that already hold a forecast should score that one
        with ``compute_loss_from_forecast`` rather than producing another
        here.

        Parameters
        ----------
        init_states : torch.Tensor
            Shape ``(B, 2, num_grid_nodes, num_state_vars)``. The two initial
            states ``[X_{t-1}, X_t]`` used to start the forecast from. Dims:
            ``B`` is batch size, ``2`` is the time index (``[X_{t-1}, X_t]``),
            ``num_grid_nodes`` is the number of spatial nodes, and
            ``num_state_vars`` is the state feature dimension.
        forcing_features : torch.Tensor
            Shape ``(B, pred_steps, num_grid_nodes, num_forcing_vars)``.
            External forcings provided at each predicted step. Dims: ``B``
            is batch size, ``pred_steps`` is the number of predicted steps,
            ``num_grid_nodes`` is the number of spatial nodes, and
            ``num_forcing_vars`` is the forcing feature dimension (already
            concatenated past/current/future windows).
        target_states : torch.Tensor
            Shape ``(B, pred_steps, num_grid_nodes, num_state_vars)``. True
            states at each predicted step, used both as the prediction
            targets and to overwrite boundary nodes while forecasting.
            Dims: same as the prediction.
        interior_mask_bool : torch.Tensor
            Shape ``(num_grid_nodes,)``, boolean. ``True`` for interior
            nodes; passed as ``mask`` to ``self.loss`` so that only interior
            nodes are scored.

        Returns
        -------
        batch_loss : torch.Tensor
            Scalar. The scoring rule applied to the forecast, averaged over
            batch and time.
        loss_components : dict of {str: torch.Tensor}
            The unweighted ``wind_advection_loss`` when enabled; empty
            otherwise.

        Raises
        ------
        ValueError
            If ``self.loss`` needs a std, the forecast carries none of its
            own and no ``per_var_std`` fallback is available; see
            ``_resolve_pred_std``.

        Notes
        -----
        Customize the deterministic objective by overriding
        ``compute_loss_from_forecast``. ``DeterministicForecastingModule``
        calls that method directly for its per-step training, validation
        and test losses. Overriding only ``compute_training_loss`` does not
        change those losses.
        """
        prediction, pred_std = self(
            init_states, forcing_features, target_states
        )
        step_losses = self.compute_loss_from_forecast(
            prediction,
            target_states,
            pred_std,
            mask=interior_mask_bool,
        )
        batch_loss = torch.mean(step_losses)
        loss_components: dict[str, torch.Tensor] = {}
        if self.wind_advection_loss is not None:
            current_states = torch.cat(
                (init_states[:, 1:2], prediction[:, :-1]), dim=1
            )
            wind_loss = self.wind_advection_loss(
                predicted_wind=self._wind_in_physical_units(prediction),
                current_wind=self._wind_in_physical_units(current_states),
                interior_mask=interior_mask_bool,
            )
            batch_loss = batch_loss + self.wind_advection_weight * wind_loss
            loss_components["wind_advection_loss"] = wind_loss
        return batch_loss, loss_components

    def _resolve_pred_std(
        self, pred_std: torch.Tensor | None
    ) -> torch.Tensor | None:
        """
        Return the std ``self.loss`` should be applied with.

        Parameters
        ----------
        pred_std : torch.Tensor or None
            Predicted standard deviation as returned by ``forward``,
            possibly ``None``.

        Returns
        -------
        torch.Tensor or None
            ``pred_std`` unchanged when given; otherwise
            ``self.per_var_std``, or ``None`` if ``self.loss`` ignores the
            std anyway.

        Raises
        ------
        ValueError
            If ``pred_std`` is ``None``, ``self.loss`` needs one, and no
            ``per_var_std`` fallback is available (this forecaster was
            constructed without ``config``).
        """
        if pred_std is not None:
            return pred_std
        if not metrics.requires_pred_std(self.loss):
            return None
        if self.per_var_std is None:
            raise ValueError(
                "No pred_std available for scoring: this forecaster's "
                "scoring rule needs one, the forecast carries no std and "
                "there is no per_var_std fallback (it was constructed "
                "without config). Pass config to the constructor, use a "
                "predictor that outputs its own std, or score with an "
                "unweighted metric."
            )
        return self.per_var_std

    def compute_loss_from_forecast(
        self,
        prediction: torch.Tensor,
        target_states: torch.Tensor,
        pred_std: torch.Tensor | None,
        mask: torch.Tensor | None = None,
        average_grid: bool = True,
        sum_vars: bool = True,
    ) -> torch.Tensor:
        """
        Apply this forecaster's scoring rule to an already-produced forecast.

        Resolves ``pred_std`` via ``_resolve_pred_std`` (substituting
        ``self.per_var_std`` when ``None`` and ``self.loss`` needs one), then
        applies ``self.loss``. Used to report the loss on a forecast the
        caller already has, at a reduction of its choosing, without
        recomputing it.

        Only the loss goes through here. Metrics unrelated to the training
        objective depend on nothing but the shapes of the three tensors
        below, so callers compute those directly from
        ``neural_lam.metrics``.

        Parameters
        ----------
        prediction : torch.Tensor
            Shape ``(..., num_grid_nodes, num_state_vars)``. Forecast to
            score.
        target_states : torch.Tensor
            Shape ``(..., num_grid_nodes, num_state_vars)``. True states to
            score against. Dims: same as ``prediction``.
        pred_std : torch.Tensor or None
            Shape ``(..., num_grid_nodes, num_state_vars)``, or ``None``.
            Predicted standard deviation for ``prediction``; ``None`` when
            the forecast carries no std, in which case ``self.per_var_std``
            is substituted if ``self.loss`` needs a std at all (see
            ``_resolve_pred_std`` for when this raises instead).
        mask : torch.Tensor or None, optional
            Shape ``(num_grid_nodes,)``, boolean. Forwarded to ``self.loss``.
        average_grid : bool, optional
            Forwarded to ``self.loss``. Default ``True``.
        sum_vars : bool, optional
            Forwarded to ``self.loss``. Default ``True``.

        Returns
        -------
        torch.Tensor
            The scoring rule's output; shape depends on ``average_grid`` and
            ``sum_vars`` (see ``neural_lam.metrics``).

        Raises
        ------
        ValueError
            If ``pred_std`` is ``None``, ``self.loss`` needs one and no
            ``per_var_std`` fallback is available; see ``_resolve_pred_std``.
        """
        pred_std = self._resolve_pred_std(pred_std)
        return self.loss(
            prediction,
            target_states,
            pred_std,
            mask=mask,
            average_grid=average_grid,
            sum_vars=sum_vars,
        )


class DeterministicARForecaster(BaseDeterministicForecaster):
    """
    Auto-regressive forecaster trained by scoring its single rollout.

    Produces its forecast by unrolling a ``StepPredictor``; the training
    objective is the one ``BaseDeterministicForecaster`` supplies.
    """

    gradient_checkpointing: bool

    def __init__(
        self,
        predictor: StepPredictor,
        datastore: BaseDatastore,
        config: NeuralLAMConfig | None = None,
        loss: str = "wmse",
        gradient_checkpointing: bool = False,
    ) -> None:
        """
        Initialize the DeterministicARForecaster.

        Parameters
        ----------
        predictor : StepPredictor
            The predictor to use for each AR step.
        datastore : BaseDatastore
            The datastore providing grid metadata and boundary masks.
        config : NeuralLAMConfig or None
            Configuration used to compute the constant per-variable std
            substituted for ``pred_std`` when ``predictor`` does not output
            its own. Needed only when ``loss`` is a scoring rule that uses a
            std; without it in that case ``compute_loss_from_forecast`` and
            ``compute_training_loss`` raise ``ValueError``. Forecasters used
            purely for inference (``forward``) can always omit it.
        loss : str, default "wmse"
            The scoring rule (from ``neural_lam.metrics``) applied by
            ``compute_training_loss``.
        gradient_checkpointing : bool, default False
            If True and in training mode, wrap each predictor call in
            ``torch.utils.checkpoint`` so its activations are recomputed in
            the backward pass instead of stored. Lowers peak memory when
            unrolling more than one step, at the cost of extra compute.
        """
        super().__init__(datastore=datastore, config=config, loss=loss)
        self.predictor = predictor
        self.gradient_checkpointing = bool(gradient_checkpointing)

    @property
    def predicts_std(self) -> bool:
        """
        Whether the forecaster predicts standard deviation.

        Returns
        -------
        bool
            ``True`` if the wrapped predictor predicts standard deviation,
            ``False`` otherwise.
        """
        return self.predictor.predicts_std

    def forward(
        self,
        init_states: torch.Tensor,
        forcing_features: torch.Tensor,
        boundary_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Unroll one auto-regressive forecast.

        Parameters
        ----------
        init_states : torch.Tensor
            Shape ``(B, 2, num_grid_nodes, num_state_vars)``. The two initial
            states ``[X_{t-1}, X_t]`` used to start the rollout from.
        forcing_features : torch.Tensor
            Shape ``(B, pred_steps, num_grid_nodes, num_forcing_vars)``.
            Forcing features for each predicted step; ``pred_steps`` defines
            the rollout length.
        boundary_states : torch.Tensor
            Shape ``(B, pred_steps, num_grid_nodes, num_state_vars)``. True
            state values used ONLY to overwrite boundary nodes at each AR
            step.

        Returns
        -------
        prediction : torch.Tensor
            Shape ``(B, pred_steps, num_grid_nodes, num_state_vars)``.
            Stacked per-step forecasts. Dims: same as ``boundary_states``.
        pred_std : torch.Tensor or None
            Shape ``(B, pred_steps, num_grid_nodes, num_state_vars)`` when
            the wrapped predictor outputs an std, otherwise ``None``. Dims:
            same as ``prediction``.
        """
        return unroll_forecast(
            self.predictor,
            init_states,
            forcing_features,
            boundary_states,
            self.boundary_mask,
            self.interior_mask,
            gradient_checkpointing=self.gradient_checkpointing
            and self.training,
        )
