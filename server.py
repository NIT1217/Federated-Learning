
import flwr as fl
import numpy as np

# Import ServerConfig from the correct module
from flwr.server import ServerConfig

# Start the Flower server
fl.server.start_server(
    server_address="localhost:8080",

    # Run Federated Learning for 3 global rounds
    config=ServerConfig(num_rounds=3)
)
