
# ============================================================
# FEDERATED LEARNING CLIENT USING FLOWER (FL) AND TENSORFLOW
# Dataset: CIFAR-10
# Model: MobileNetV2
# ============================================================

# TensorFlow: Used to build, compile, train and evaluate the CNN model
import tensorflow as tf

# Flower: Federated Learning framework used for client-server communication
import flwr as fl

# NumPy: Used for working with model parameters (weights and biases)
import numpy as np


# ============================================================
# STEP 1: LOAD THE CIFAR-10 DATASET
# ============================================================

# CIFAR-10 contains 60,000 color images of size 32x32.
# It has 10 classes such as airplane, automobile, bird, cat, etc.
#
# Training dataset:
#   x_train -> Training images
#   y_train -> Training labels
#
# Testing dataset:
#   x_test  -> Testing images
#   y_test  -> Testing labels

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()


# ============================================================
# STEP 2: PREPROCESS THE DATA
# ============================================================

# Convert pixel values from the range [0, 255] to [0, 1].
# Normalization helps the neural network train more effectively.

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# ============================================================
# STEP 3: CREATE THE GLOBAL MODEL ARCHITECTURE
# ============================================================

# MobileNetV2 is a CNN architecture used for image classification.
#
# input_shape=(32, 32, 3):
#   32 -> Image height
#   32 -> Image width
#   3  -> RGB channels
#
# classes=10:
#   CIFAR-10 has 10 output classes.
#
# weights=None:
#   The model starts with randomly initialized weights.
#   No pretrained ImageNet weights are used.
#
# IMPORTANT:
#   In Federated Learning, all clients must use the same
#   model architecture so their parameters can be aggregated.

model = tf.keras.applications.MobileNetV2(
    input_shape=(32, 32, 3),
    classes=10,
    weights=None
)


# ============================================================
# STEP 4: COMPILE THE MODEL
# ============================================================

# optimizer="adam":
#   Updates model weights using the Adam optimization algorithm.
#
# loss="sparse_categorical_crossentropy":
#   Used because CIFAR-10 labels are integer encoded (0 to 9).
#
# metrics=["accuracy"]:
#   Measures the percentage of correctly classified images.

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# STEP 5: CREATE THE FLOWER CLIENT
# ============================================================

# NumPyClient is a Flower client interface.
#
# Each client:
#   1. Receives global model parameters from the server.
#   2. Trains the model using its local dataset.
#   3. Sends updated parameters back to the server.
#   4. Evaluates the received global model when requested.

class FlowerClient(fl.client.NumPyClient):

    # --------------------------------------------------------
    # METHOD 1: GET PARAMETERS
    # --------------------------------------------------------

    # The server requests the client's current model parameters.
    #
    # Model parameters include:
    #   - Weights
    #   - Biases
    #
    # get_weights() returns the model parameters as NumPy arrays.

    def get_parameters(self, config):
        return model.get_weights()


    # --------------------------------------------------------
    # METHOD 2: LOCAL TRAINING (FIT)
    # --------------------------------------------------------

    # This method is called by the Flower server when the client
    # is selected for a federated training round.
    #
    # parameters:
    #   Global model parameters received from the server.
    #
    # config:
    #   Configuration information sent by the server.
    #
    # Return values:
    #   1. Updated local model parameters
    #   2. Number of training examples used
    #   3. Additional metrics (dictionary)

    def fit(self, parameters, config):

        # STEP 1:
        # Replace local model weights with global model weights.
        #
        # This ensures that the client starts training from
        # the latest global model rather than random weights.

        model.set_weights(parameters)


        # STEP 2:
        # Perform local training on the client's own dataset.
        #
        # epochs=10:
        #   The client trains the model for 10 local epochs.
        #
        # batch_size=32:
        #   32 images are processed in one batch.
        #
        # NOTE:
        #   In a real FL setup, each client should have its
        #   own private local dataset.

        model.fit(
            x_train,
            y_train,
            epochs=10,
            batch_size=32
        )


        # STEP 3:
        # Send updated model parameters to the Flower server.
        #
        # len(x_train):
        #   Number of local training examples.
        #
        # The server uses this value for weighted aggregation
        # in Federated Averaging (FedAvg).

        return model.get_weights(), len(x_train), {}


    # --------------------------------------------------------
    # METHOD 3: GLOBAL MODEL EVALUATION
    # --------------------------------------------------------

    # The server calls this method to evaluate the model.
    #
    # parameters:
    #   Global model parameters received from the server.
    #
    # Return values:
    #   1. Loss
    #   2. Number of test examples
    #   3. Evaluation metrics (accuracy)

    def evaluate(self, parameters, config):

        # STEP 1:
        # Load the global model parameters into the local model.

        model.set_weights(parameters)


        # STEP 2:
        # Evaluate the model on the test dataset.
        #
        # evaluate() returns:
        #   loss
        #   accuracy

        loss, accuracy = model.evaluate(
            x_test,
            y_test,
            verbose=0
        )


        # STEP 3:
        # Return evaluation results to the Flower server.

        return loss, len(x_test), {"accuracy": accuracy}


# ============================================================
# STEP 6: START THE FLOWER CLIENT
# ============================================================

# server_address="localhost:8080":
#   Connects the client to the Flower server running locally
#   on port 8080.
#
# Flower server must be started before this client.
#
# The server coordinates training rounds and aggregates
# client model parameters using a strategy such as FedAvg.

fl.client.start_numpy_client(
    server_address="localhost:8080",
    client=FlowerClient()
)


