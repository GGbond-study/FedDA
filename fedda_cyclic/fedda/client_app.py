"""fedavg: A Flower / PyTorch app."""

import torch
from typing import OrderedDict
import numpy as np

from flwr.client import ClientApp, NumPyClient
from flwr.common import Array, ArrayRecord, Context, NDArrays
from fedda.dataset_ import load_data, load_data_3, load_data_cs_2, load_data_cs_4
from fedda.Segformer import Segformer
from fedda.task import train, test, save_model_by_dice, train_, select_client


# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, valloader, local_epochs, client_state, partition_id):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        #print(f"使用设备: {self.device}")
        self.client_state = client_state
        self.net.to(self.device)
        self.partition_id = int(partition_id)
        if not self.client_state.array_records:
            # Ensure statefulness of error feedback buffer.
            self.client_state.array_records["local_discriminator"] = ArrayRecord(
                OrderedDict({"initialisation": Array(np.array([-1]))})
            )

    def save_dis_statedict(self) -> None:
        """Save contents of state_dict related to BN layers."""
        dis_state = OrderedDict(
            {
                name: Array(val.cpu().numpy())
                for name, val in self.net.state_dict().items()
                if "discriminator" in name
            }
        )
        self.client_state.array_records["local_discriminator"] = ArrayRecord(
            dis_state
        )

    def get_weights(self):
        self.save_dis_statedict()
        return [
            val.cpu().numpy()
            for name, val in self.net.state_dict().items()
            if "discriminator" not in name
        ]   
    
    def set_weights(self, parameters: NDArrays) -> None:
        """Set model parameters from a list of NumPy ndarrays Exclude the bn.
        layer if available.
        """
        keys = [k for k in self.net.state_dict().keys() if "discriminator" not in k]
        params_dict = zip(keys, parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=False)


        # Now also load from bn_state_dir
        if (
            "initialisation"
            not in self.client_state.array_records["local_discriminator"].keys()
        ):  # It won't exist in the first round
            discriminator_state = {
                k: torch.tensor(v.numpy())
                for k, v in self.client_state.array_records[
                    "local_discriminator"
                ].items()
            }
            self.net.load_state_dict(discriminator_state, strict=False)
    

    def fit(self, parameters, config):
        self.set_weights(parameters)
        
        if config["current_round"] < 3:
            train_loss, feature_all = train_(self.net, self.trainloader, self.local_epochs, self.device)
        else:
            target_client = select_client(recent_client=self.partition_id, num_client=2)
            target_feature = torch.from_numpy(parameters[-1][int(target_client)])
            target_feature = target_feature.to(self.device)
            train_loss, feature_all = train(
                self.net,
                self.trainloader,
                self.local_epochs,
                self.device,
                target_feature,
            )

        para = self.get_weights()
        para.append(self.partition_id)
        para.append(feature_all.detach().cpu().numpy())
        return (
            para,
            len(self.trainloader.dataset),
            {"train_loss": train_loss},
        )

    def evaluate(self, parameters, config):
        self.set_weights(parameters)
        Dice = test(self.net, self.valloader, self.device)
        save_model_by_dice(self.net, f"./models_2_cs_2/{self.partition_id}", Dice, max_keep = 1)
        return float(Dice), len(self.valloader.dataset), {"dice": float(Dice)}


def client_fn(context: Context):
    # Load model and data
    net = Segformer(num_classes=5)
    partition_id = context.node_config["partition-id"]
    #num_partitions = context.node_config["num-partitions"]
    trainloader, valloader = load_data_cs_2()
    trainloader = trainloader[(int(partition_id))]
    local_epochs = context.run_config["local-epochs"]
    client_state = context.state
    # Return Client instance
    return FlowerClient(net, trainloader, valloader, local_epochs, client_state, partition_id).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
