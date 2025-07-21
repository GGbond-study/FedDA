"""my-app: A Flower / PyTorch server app."""

import numpy as np
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg

from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from .aggregate import aggregate, aggregate_inplace, weighted_loss_avg, aggregate_inplace_without_last


class FedDA(FedAvg):
    def aggregate_fit(
        self,
        server_round,
        results,
        failures,
    ):
        """Aggregate fit results using weighted average."""
        if not results:
            return None, {}
        # Do not aggregate if there are failures and failures are not accepted
        if not self.accept_failures and failures:
            return None, {}
        ########
        print(server_round,"#################################################")
        client_arrays = [None] * len(results) 
        for i in range(len(results)):
            ref_params = parameters_to_ndarrays(results[i][1].parameters)
            idx = int(ref_params[-2])

            client_arrays[idx] = ref_params[-1]

        ############
        if self.inplace:
            # Does in-place weighted average of results
            aggregated_ndarrays = aggregate_inplace(results)
        else:
            # Convert results
            weights_results = [
                (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
                for _, fit_res in results
            ]
            aggregated_ndarrays = aggregate(weights_results)

        aggregated_ndarrays.append(client_arrays)

        for i, param in enumerate(aggregated_ndarrays):
            #print(f"参数 {i}: 类型 = {type(param)}, 形状 = {getattr(param, 'shape', '未知')}")
            if not isinstance(param, np.ndarray):
                #print(f"警告: 参数 {i} 不是NumPy数组，类型为 {type(param)}")
                # 尝试转换为NumPy数组
                aggregated_ndarrays[i] = np.array(param)

        parameters_aggregated = ndarrays_to_parameters(aggregated_ndarrays)

        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}

        return parameters_aggregated, metrics_aggregated