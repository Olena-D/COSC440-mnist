from __future__ import absolute_import
from matplotlib import pyplot as plt
import numpy as np
from preprocess import get_data
import gzip, os
import constants as const

class Model:
    """
    This model class will contain the architecture for
    your single layer Neural Network for classifying MNIST with
    batched learning. Please implement the TODOs for the entire
    model but do not change the method and constructor arguments.
    Make sure that your Model class works with multiple batch
    sizes. Additionally, please exclusively use NumPy and
    Python built-in functions for your implementation.
    """

    def __init__(self):
        self.input_size = const.img_size # Size of image vectors
        self.num_classes = const.num_of_classes # Number of classes/possible labels
        self.batch_size = 100
        self.learning_rate = 0.5

        self.W = np.zeros((const.num_of_classes, const.img_size))
        self.b = np.zeros(const.num_of_classes)

    def call(self, inputs):
        """
        Does the forward pass on an batch of input images.
        :param inputs: normalized (0.0 to 1.0) batch of images,
                       (batch_size x 784) (2D), where batch can be any number.
        :return: output, unscaled output values for each class per image # (batch_size x 10)
        """
        # The number of columns in the first matrix must equal the number of rows in the second matrix.
        # The resulting matrix AB will have the outer dimensions: m x k (the rows of the first and columns of the second)
        result = np.dot(inputs, self.W.T) + self.b
        return result

    def back_propagation(self, inputs, outputs, labels):
        """
        Returns the gradients for model's weights and biases
        after one forward pass. The learning algorithm for updating weights
        and biases is the Perceptron Learning Algorithm discussed in
        lecture (and described in the assignment writeup). This function should
        handle a batch_size number of inputs by taking the average of the gradients
        across all inputs in the batch.
        :param inputs: batch inputs (a batch of images)
        :param outputs: matrix that contains the unscaled output values of each
        class for each image
        :param labels: true labels
        :return: gradient for weights, and gradient for biases
        """
        # HINT: np.argmax(outputs, axis=1) will give the index of the largest output
        
        pred_idxs = np.argmax(outputs, axis=1) #(100)
        
        pred_encode = np.eye(self.num_classes)[pred_idxs] # (100, 10)
        label_encode = np.eye(self.num_classes)[labels] # (100, 10)
        
        coef = label_encode - pred_encode
        num_inputs = len(inputs)
        
        d_weights = np.dot(coef.T, inputs) / num_inputs # (10, 784)
        d_biases = np.dot(coef.T, np.ones(num_inputs)) / num_inputs # (10)
        
        return d_weights, d_biases

    def accuracy(self, outputs, labels):
        """
        Calculates the model's accuracy by comparing the number
        of correct predictions with the correct answers.
        :param outputs: result of running model.call() on test inputs
        :param labels: test set labels
        :return: Float (0,1) that contains batch accuracy
        """
        
        compared = np.equal(labels, np.argmax(outputs, axis=1))
        result = 1 - (compared == False).sum() / compared.size
        return result

    def gradient_descent(self, gradW, gradB):
        """
        Given the gradients for weights and biases, does gradient
        descent on the Model's parameters.
        :param gradW: gradient for weights
        :param gradB: gradient for biases
        :return: None
        """
        
        self.W += (gradW * self.learning_rate)
        self.b += (gradB * self.learning_rate)
        
def train(model, train_inputs, train_labels):
    """
    Trains the model on all of the inputs and labels.
    :param model: the initialized model to use for the forward
    pass and backward pass
    :param train_inputs: train inputs (all inputs to use for training)
    :param train_inputs: train labels (all labels to use for training)
    :return: None
    """

    # TODO: Iterate over the training inputs and labels, in model.batch_size increments
    for start in range(0, len(train_inputs), model.batch_size):
        inputs = train_inputs[start:start+model.batch_size]
        labels = train_labels[start:start+model.batch_size]

        # TODO: For every batch, compute then descend the gradients for the model's weights
        probabilities = model.call(inputs)
        gradientsW, gradientsB = model.back_propagation(inputs, probabilities, labels)
        model.gradient_descent(gradientsW, gradientsB)


def test(model, test_inputs, test_labels):
    """
    Tests the model on the test inputs and labels. For this assignment,
    the inputs should be the entire test set, but in the future we will
    ask you to batch it instead.
    :param test_inputs: MNIST test data (all images to be tested)
    :param test_labels: MNIST test labels (all corresponding labels)
    :return: accuracy - Float (0,1)
    """
    output = model.call(test_inputs)
    result = model.accuracy(output, test_labels)
    return result

def visualize_results(image_inputs, probabilities, image_labels):
    """
    Uses Matplotlib to visualize the results of our model.
    :param image_inputs: image data from get_data()
    :param probabilities: the output of model.call()
    :param image_labels: the labels from get_data()

    NOTE: DO NOT EDIT

    :return: doesn't return anything, a plot should pop-up
    """
    images = np.reshape(image_inputs, (-1, 28, 28))
    predicted_labels = np.argmax(probabilities, axis=1)
    num_images = images.shape[0]

    fig, axs = plt.subplots(ncols=num_images)
    fig.suptitle("PL = Predicted Label\nAL = Actual Label")
    for ind, ax in enumerate(axs):
        ax.imshow(images[ind], cmap="Greys")
        ax.set(title="PL: {}\nAL: {}".format(predicted_labels[ind], image_labels[ind]))
        plt.setp(ax.get_xticklabels(), visible=False)
        plt.setp(ax.get_yticklabels(), visible=False)
        ax.tick_params(axis='both', which='both', length=0)
    plt.show()


def main(mnist_data_folder):
    """
    Read in MNIST data, initialize your model, and train and test your model
    for one epoch. The number of training steps should be your the number of
    batches you run through in a single epoch. You should receive a final accuracy on the testing examples of > 80%.
    :return: None
    """
    
    train_inputs, train_labels = get_data(
        os.path.join(mnist_data_folder, const.train_image_file),
        os.path.join(mnist_data_folder, const.train_label_file),
        const.num_train_examples)
    
    test_inputs, test_labels = get_data(
        os.path.join(mnist_data_folder, const.test_image_file),
        os.path.join(mnist_data_folder, const.test_label_file),
        const.num_test_examples)

    model = Model()
    train(model, train_inputs, train_labels)
        
    accuracy = test(model, test_inputs, test_labels)
    print("Accuracy:", accuracy)

    visualize_results(test_inputs[:10], model.call(test_inputs[:10]), test_labels[:10])

    print("end of assignment 1")


if __name__ == '__main__':
    #TODO: you might need to change this to something else if you run locally
    main("./MNIST_data")
