# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/model.py # noqa: E501


from collections.abc import Callable

from chemprop import models, nn

from .config import ModelConfig

MESSAGE_PASSING_FACTORIES: dict[str, Callable[..., nn.MessagePassing]] = {
    "bond": nn.BondMessagePassing,
    "atom": nn.AtomMessagePassing,
}


def build_message_passing(config: ModelConfig) -> nn.MessagePassing:
    factory = MESSAGE_PASSING_FACTORIES[config.message_passing]
    return factory(
        d_h=config.hidden_size, depth=config.depth, dropout=config.message_dropout
    )


def build_model(config: ModelConfig, n_descriptors: int) -> models.MPNN:
    message_passing = build_message_passing(config)
    predictor = nn.RegressionFFN(
        input_dim=message_passing.output_dim + n_descriptors,
        hidden_dim=config.ffn_hidden_size,
        n_layers=config.ffn_layers,
        dropout=config.ffn_dropout,
    )
    return models.MPNN(
        message_passing,
        nn.MeanAggregation(),
        predictor,
        batch_norm=config.batch_norm,
        warmup_epochs=config.warmup_epochs,
        init_lr=config.init_lr,
        max_lr=config.max_lr,
        final_lr=config.final_lr,
    )
