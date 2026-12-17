import gzip
import struct
import numpy as np
import constants as const

def _get_images(file_path, num_img):
    
    with gzip.open(file_path, 'rb') as f:
        
        # if one wish to read data stored in the header uncomment the next line. Image file stores data in big endian format.
        #_, num_img, rows, cols = struct.unpack('>IIII', f.read(const.image_file_header_size))
        
        _ = f.read(const.image_file_header_size)
        
        num_of_bytes = num_img * const.img_size
        
        # no need to specify byte order for a single byte
        dt = np.dtype(np.uint8)
        data = np.frombuffer(f.read(), dt, num_of_bytes)
        data = (data.astype(np.float32)) / const.max_val
        
        # Clipping some of the pixels gets a bit of boost in accuracy (0.885). Combine with batch_size = 250 to get accuracy up to 0.8971
        #data[data < 0.015] = 0
        
        data = data.reshape(num_img, const.img_size)
        
        return data
    
def _get_labels(file_path, num_items):
    
    with gzip.open(file_path, 'rb') as f:
        # if one wish to read data stored in the header uncomment the next line. Label file stores data in big endian format.
        # _, num_items = struct.unpack('>II', f.read(const.label_file_header_size))
        
        _ = f.read(const.label_file_header_size)
        
        dt = np.dtype(np.int8)
        data = np.frombuffer(f.read(), dt, num_items)
        
        return data

def get_data(inputs_file_path, labels_file_path, num_examples):
    """
    Takes in an inputs file path and labels file path, unzips both files,
    normalizes the inputs, and returns (NumPy array of inputs, NumPy
    array of labels). Read the data of the file into a buffer and use
    np.frombuffer to turn the data into a NumPy array. Keep in mind that
    each file has a header of a certain size. This method should be called
    within the main function of the assignment.py file to get BOTH the train and
    test data. If you change this method and/or write up separate methods for
    both train and test data, we will deduct points.

    Hint: look at the writeup for sample code on using the gzip library

    :param inputs_file_path: file path for inputs, something like
    'MNIST_data/t10k-images-idx3-ubyte.gz'
    :param labels_file_path: file path for labels, something like
    'MNIST_data/t10k-labels-idx1-ubyte.gz'
    :param num_examples: used to read from the bytestream into a buffer. Rather
    than hardcoding a number to read from the bytestream, keep in mind that each image
    (example) is 28 * 28, with a header of a certain number.
    :return: NumPy array of inputs as float32 and labels as int8
    """
    
    images = _get_images(inputs_file_path, num_examples)
    labels = _get_labels(labels_file_path, num_examples)
        
    return images, labels