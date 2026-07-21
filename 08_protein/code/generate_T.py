import numpy as np


def give_num(num=16, l=4, m=4):
    a = np.arange(num).reshape(l, m)
    return np.transpose(a, [1, 0]).reshape(-1)


def Generator_matrix(size=16, l=4, m=4):
    num_list = give_num(size, l, m)
    matrix = np.zeros((size, size))
    for i, num in enumerate(num_list):
        matrix[i][num] = 1
    return matrix
