import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import numpy as np

# Author: Anthony Snider (adapted from programs 4/5)

# simple implementation of RMSE loss criterion for use during training or elsewhere if needed
class RMSELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, pred: torch.Tensor, actual: torch.Tensor):
        return torch.sqrt(self.mse(pred, actual) + self.eps)

def train(epochs:int, model:nn.Module, xdata:torch.Tensor, ydata:torch.Tensor, batch_size=-1, scaler:StandardScaler | None = None, loss_func:int = 1, opt_method:int = 1, eval_metric = 1, lr:float = 0.01, validation_X = None, validation_y = None, diagnostics: bool = True) -> tuple[list, list, list, list]:
    '''Train the given model using the given data
    Params:
        epochs: # of epochs to train for
        model: model to train
        xdata: training data to use for prediction
        ydata: true training values to predict against
        batch_size: minibatch size to use, -1 does a full batch each pass.
        scaler: scaler used for normalization of target values, if any
        loss_func: integer taking values 1 or 2 to choose loss function -- 1=MSE, 2=Huber
        opt_method: integer taking values 1 or 2 to choose optimization method -- 1=SGD, 2=Adam
        eval_metric = integer taking values 1 or 2 to choose evaluation metric -- 1=RMSE, 2=MAE
        lr: learning rate
        validation_X: validation data (features) to use for model prediction, if provided
        validation_y: target tensor to use for validation, if provided
        diagnostics: boolean indicating whether to print out diagnostic information
    Returns:
        Four lists of evaluation metrics -- one eval. value for every epoch. First and second lists are training accuracy. Third and fourth lists are validation accuracy (or None if no
        validation set was passed). First and third lists use normalized values, second and fourth lists use raw values'''

    #Construct the loss function
    match loss_func:
        case 1: criterion = torch.nn.MSELoss()
        case 2: criterion = torch.nn.HuberLoss()
        case _: raise ValueError("Invalid loss function passed, please pass 1 or 2")

    # Construct the optimizer
    match opt_method:
        case 1: optimizer = torch.optim.SGD(model.parameters(), lr = lr)
        case 2: optimizer = torch.optim.Adam(model.parameters(), lr = lr) # lr is learning rate
        case _: raise ValueError("Invalid optimization method passed, please pass 1 or 2")

    # Construct the evaluation metric/criterion
    match eval_metric:
        case 1: eval_criterion = RMSELoss()
        case 2: eval_criterion = torch.nn.L1Loss()
        case _: raise ValueError("Invalid evaluation metric passed, please pass 1 or 2")

    losses_curve = []
    losses_curve_raw = []
    validation_accs = []
    validation_accs_raw = []

    # Gradient Descent
    loss = None
    for epoch in range(epochs):
        # Forward pass: Compute predicted y by passing x to the model
        Y_pred = model(xdata)
        # print(Y_pred.shape)
        # Compute and print loss
        loss = criterion(Y_pred, ydata)
        model.eval()
        with torch.no_grad():
            if scaler is not None and scaler.scale_ is not None and scaler.mean_ is not None:
                Y_pred_raw = Y_pred * scaler.scale_[0] + scaler.mean_[0]
                Y_actual_raw = ydata * scaler.scale_[0]+ scaler.mean_[0]
                losses_curve_raw.append(eval_criterion(Y_pred_raw, Y_actual_raw))
            eval_acc = eval_criterion(Y_pred, ydata)
            losses_curve.append(eval_acc)
            if validation_X is not None and validation_y is not None:
                Y_val_pred = model(validation_X)
                validation_acc = eval_criterion(Y_val_pred, validation_y)
                validation_accs.append(validation_acc)
                if scaler is not None and scaler.scale_ is not None and scaler.mean_ is not None:
                    Y_val_pred_raw = Y_val_pred * scaler.scale_[0] + scaler.mean_[0]
                    Y_val_raw = validation_y * scaler.scale_[0]+ scaler.mean_[0]
                    validation_accs_raw.append(eval_criterion(Y_val_pred_raw, Y_val_raw))
        if (diagnostics and epoch % 1 == 0):
            print('epoch: ', epoch,' loss: ', loss.item())
        
        model.train()
        # Zero gradients, perform a backward pass, and update the weights.
        optimizer.zero_grad()

        # perform a backward pass (backpropagation)
        loss.backward()

        # Update the parameters
        optimizer.step()
    return losses_curve, losses_curve_raw, validation_accs, validation_accs_raw