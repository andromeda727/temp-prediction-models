# temp-prediction-models

In this repository, we explore the effectiveness of various different neural networks at predicting next-day maximum and minimum temperature using the [Jena Climate Dataset from Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate).

## Models

We implemented 4 different neural network models:

- Standard MLP

- Standard Transformer (Sinusoidal, Standard MLP Head)

- Custom CNN (multi-layered with non-standard activations, MLP at end)

- Custom Transformer (Learned Positional Encodings, CNN->MLP head)

See more details about each model and their architectures within their respective Python files in `models/`.

## Repository Structure

This repository is organized into a few different folders: `data/`, `models/`, and `train/`, which contain python code pertaining to each of those steps in our ML process.

- `data/` contains the original csv file, as well as a restructured/processed data `.npz` file for use with the models, and the python code used to create that processed data.

- `models/` contains each of our NN models, described above.
- `models/saved/` includes pre-trained models, stored as sets of weights, which can be loaded and used without having to re-train.

- `train/` contains python code for training our models.

- `figures/` contains evaluation data of models, used to track train and validation performance, including monitoring for overfitting and hyperparameter tweaking.

In the root of the repo, there is also a `main.py` script responsible for using all of the above code to complete the ML process from start to finish.

## Guide for Running the Code / Testing the Models

The repository is currently set up to load and test pre-trained models as stored in `models/saved/`. Running `main.py` as is will print out training, validation, and test RMSEs and MAEs for each model to the terminal.

If you would like to train the models yourself, or play with the hyperparameters of the models, everything you need to do so is in `main.py`.

### How to re-train the models

- If you would like to change the preset seed, you can do so by modifying line 25 (`seed = ...`) in `main.py`.
- To enable training of models, rather than loading of stored weights, change the variable `pre_trained` to `False` in `main.py`.
- Save and run the code once more, and the models will be run through training once again. **Note that the previously saved weights/models will be overwritten!**

### How to modify the training loop and hyperparameters

- To modify the training loop (e.g. number of epochs to train for, loss function to use, evaluation metric, etc.), you can do so by tweaking the passed values to `train()` for each model -- lines 105 through 111 in `main.py`. See `train()`'s docstring/definition for an overview of what each parameter does.
- To modify the model hyperparameters (e.g. hidden dimension widths, number of transformer heads, embedding_dim, etc.), you can do so by tweaking the values passed to each model initializer -- lines 89 through 93 in `main.py`. See each model's `__init__()` definition (in `models/{model}.py`) for a look at the modifiable (hyper)parameters.
- If you would like to omit model testing, (only complete training and validation), change the variable `do_test` in `main.py` to `False`.
