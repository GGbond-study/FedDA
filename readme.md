## Project Introduction

This project is a federated learning project based on PyTorch, MMsegmentation, and the Flower federated learning framework. It aims to enable multiple clients (e.g., different devices or data sources) to collaboratively train an image segmentation model while preserving data privacy through federated learning. PyTorch is a popular deep learning framework that offers powerful capabilities and flexibility. MMsegmentation is an open-source library for image segmentation tasks, built on top of PyTorch, and provides a wide range of segmentation models and tools. Flower is an open-source federated learning framework that facilitates communication and collaboration between clients and the server in federated learning. By combining these three components, this project can efficiently perform distributed training while ensuring data security and privacy. It is suitable for scenarios where image segmentation models need to be trained across multiple data sources.

## Getting Started

### Prerequisites

- **Python**: Ensure you have Python installed on your system. This project is compatible with Python 3.8 and above.
- **Dependencies**: This project relies on several libraries, including PyTorch, MMsegmentation, and Flower. Make sure you have these installed. You can install them using pip:

```bash
pip install torch torchvision mmsegmentation flower
```

### Project Structure

The project is organized as follows:

```
data/                # Directory for storing datasets
readme.md            # This file
fedda_cyclic/
fedda_joint/
├── fedda/              # Directory for storing model definitions and checkpoints
  ├── __init__.py            
  ├── client_app.py            # Client for federated learning
  ├── server_app.py            # Server for federated learning
  ├── dataset_.py
  ├── Segformer.py            # Model
  ├── test.py        
  └── task.py
├── pyproject.toml
├── .gitignore
└── README.md            
```

### Starting the Project

1. **Prepare the Data**: Place your dataset in the `data/` directory. Ensure that the data is properly formatted and split into training and validation sets.

2. **Configure the Project**: Open the `config.yaml` file and adjust the settings according to your needs. This file contains parameters such as the number of clients, batch size, number of rounds, and model hyperparameters.

3. **Start the Project**:
   - Open a terminal and navigate to the project directory.
   - Run the server script using the following command:
   - 
For FedDA-cyclic:
```bash
cd fedda_cyclic 
flwr run
```

For FedDA_joint:
```bash
cd fedda_joint
flwr run
```

5. **Monitor the Training Process**: The server will log the progress of the federated learning process, including the loss and accuracy metrics for each round.

### Notes

- **Data Privacy**: Ensure that the data on each client is kept private and not shared directly with the server. The federated learning framework ensures that only model updates are communicated between clients and the server.
- **Model Customization**: You can customize the model architecture by modifying the files in the `Segformer.py` directory. 
- **Scalability**: This project can be scaled to include more clients by simply running additional instances of the client script with different client IDs.

## Conclusion

This project provides a basic setup for federated learning using PyTorch, MMsegmentation, and Flower. It is designed to be flexible and extensible, allowing you to experiment with different models, datasets, and federated learning strategies. Feel free to modify and enhance the project to suit your specific needs.

If you have any questions or encounter any issues, please feel free to reach out. Happy coding!
