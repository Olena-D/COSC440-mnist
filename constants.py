# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 21:48:35 2026

@author: El
"""

train_image_file = 'train-images-idx3-ubyte.gz'
train_label_file = 'train-labels-idx1-ubyte.gz'

test_image_file = 't10k-images-idx3-ubyte.gz'
test_label_file = 't10k-labels-idx1-ubyte.gz'

image_file_header_size = 16
label_file_header_size = 8

num_train_examples = 60000
num_test_examples = 10000

max_val = 255

num_of_classes = 10
img_size = 784 # 28*28