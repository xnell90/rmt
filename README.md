# Random Matrix Theory - Broadening Project

## Introduction

This is the code repository for the Random Matrix Theory Broadening Project paper. As you can see, there are three jupyter notebooks where each notebook corresponds to a numerical section from the paper. So to find the python code that corresponds to a specific section of the paper, simply click on one of the notebooks.

To run the notebooks locally, I'd recommend following the steps below:
 * Clone this repository,
 * Create a folder called data within your local copy of the repository,
 * Inside the data folder, download the mnist dataset from [this link](https://github.com/phoebetronic/mnist). Be sure to unzip the files so that **Experiment 1 - Pre Grokking.ipynb** can load the dataset. You should have two csv files: *mnist_train.csv* and *mnist_test.csv*,
 * Create a conda environment and install the necessary packages (numpy, pandas, sklearn, pytorch, etc.). For more details how to install pytorch that allows GPU usage, see [this link](https://pytorch.org/get-started/locally). And finally,
 * Run all notebooks and see if there are no errors.

## System Specifications

All notebooks ran locally using the following machine specifications:

 1. (CPU) Intel Core i7-14700F 20-Core Processor
 2. (GPU) NVIDIA GeForce RTX 5060 Ti
 3. (RAM) 32 GB