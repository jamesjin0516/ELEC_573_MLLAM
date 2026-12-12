# Standard library
from pathlib import Path

# Third-party
import torch

# First-party
from neural_lam import api
from neural_lam.create_graph_with_wmg import create_graph_from_datastore
from neural_lam.models import HiLAM

# Local
from .dummy_datastore import DummyDatastore


def test_hi_lam_grid_node_embedding_extraction():
    datastore = DummyDatastore(n_grid_points=100, n_timesteps=4)
    graph_name = "small_hierarchical"
    graph_path = Path(datastore.root_path) / "graph" / graph_name
    create_graph_from_datastore(
        datastore=datastore,
        output_root_path=str(graph_path),
        archetype="hierarchical",
        mesh_grid_distance_ratio=1.0,
        max_num_levels=2,
    )
    predictor = HiLAM(
        datastore=datastore,
        graph_name=graph_name,
        hidden_dim=8,
        hidden_layers=1,
        processor_layers=1,
        output_std=True,
    )
    predictor.eval()

    batch_size = 2
    prev_state = torch.randn(batch_size, 100, 5)
    prev_prev_state = torch.randn_like(prev_state)
    forcing = torch.randn(batch_size, 100, 6)

    with torch.inference_mode():
        expected_state, expected_std = predictor(
            prev_state,
            prev_prev_state,
            forcing,
        )
        state, pred_std, embeddings = predictor.forward_with_grid_embeddings(
            prev_state,
            prev_prev_state,
            forcing,
        )
    extracted_embeddings = api.extract_grid_node_embeddings(
        predictor,
        prev_state,
        prev_prev_state,
        forcing,
    )

    assert embeddings.shape == (batch_size, 100, predictor.hidden_dim)
    assert embeddings.shape[1] == predictor.num_grid_nodes
    assert torch.allclose(state, expected_state)
    assert pred_std is not None and expected_std is not None
    assert torch.allclose(pred_std, expected_std)
    assert torch.allclose(embeddings, extracted_embeddings)
