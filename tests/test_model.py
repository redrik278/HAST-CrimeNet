import torch

from hast_crimenet.models.hast_crimenet import HASTCrimeNet


def test_model_forward_shapes():
    model = HASTCrimeNet(
        num_units=6,
        num_crimes=5,
        num_sources=3,
        context_dim=4,
        sequence_length=6,
        d_model=32,
        temporal_layers=1,
        spatial_layers=1,
        attention_heads=4,
        hidden_dim=64,
        adapter_bottleneck=8,
        dropout=0.1,
    )
    batch = {
        "temporal": torch.randn(7, 6, 1),
        "temporal_mask": torch.zeros(7, 6, 1),
        "context": torch.randn(7, 4),
        "context_mask": torch.zeros(7, 4),
        "month": torch.randn(7, 2),
        "unit_id": torch.randint(0, 6, (7,)),
        "crime_id": torch.randint(0, 5, (7,)),
        "source_id": torch.randint(0, 3, (7,)),
        "label": torch.randint(0, 3, (7,)),
    }
    output = model(batch)
    assert output.logits.shape == (7, 3)
    assert output.gates.shape == (7, 3)
    assert torch.allclose(output.gates.sum(dim=1), torch.ones(7), atol=1e-5)
