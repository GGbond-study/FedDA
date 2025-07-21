"""fedavg: A Flower / PyTorch app."""

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from fedda.task import get_weights
from fedda.Segformer import Segformer
from fedda.fedda import FedDA


def fit_config(server_round: int):
    config = {
        "current_round": server_round,
    }
    return config

def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Initialize model parameters
    ndarrays = get_weights(Segformer(num_classes=5))
    parameters = ndarrays_to_parameters(ndarrays)

    # Define strategy
    strategy = FedDA(
        fraction_fit=fraction_fit,
        fraction_evaluate=0.4,
        min_available_clients=2,
        initial_parameters=parameters,
        on_fit_config_fn=fit_config,
    )
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
