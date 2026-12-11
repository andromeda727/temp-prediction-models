import torch
from data import process_data
from pathlib import Path
from models.standard_MLP import StandardMLP
from models.standard_transformer import SETN
from models.custom_cnn import CustomCNN
from models.custom_transformer import CETN
from train.train import train
from pathlib import Path
import numpy as np
from lightning.fabric import seed_everything
import einops
import matplotlib
from matplotlib import pyplot as plt
from train.train import RMSELoss

# Author: James Connolly & Anthony Snider
# Initial versions by James, updates and later versions, including current, by Anthony

def main():
    pre_trained = False # flag indicating whether to pull pre-trained model parameters or train models from scratch
    do_test = True # flag indicating whether to perform final testing on models and display results

    # set a manual, constant seed for most random number generators (numpy, torch, etc.)
    seed=42
    seed_everything(seed, workers=True)

    # Verify the installation and check the version
    print(torch.__version__)

    # Check if CUDA (GPU support) is available
    print(torch.cuda.is_available())
    device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
    
    root = Path(__file__).resolve().parent
    path_raw = root / "data" / "jena_climate_2009_2016.csv"
    path_processed = root / "data" / "jena_climate_data_processed.npz"

    check, scaler = process_data.create_processed_data(path_raw, path_processed, overwrite=True)

    assert check
    # load processed data from file (npz)
    with np.load(path_processed) as data:
        X_train = torch.tensor(data['X_train'], dtype=torch.float32).to(device)
        y_train = torch.tensor(data['y_train'], dtype=torch.float32).to(device)
        X_val = torch.tensor(data['X_validate'], dtype=torch.float32).to(device)
        y_val = torch.tensor(data['y_val'], dtype=torch.float32).to(device)
        X_test = torch.tensor(data['X_test'], dtype=torch.float32).to(device)
        y_test = torch.tensor(data['y_test'], dtype=torch.float32).to(device)
        print(f"Days: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    print(f'Training data shape: {X_train.shape}\n')

    # make sure y tensors are in correct shape
    y_train, y_val, y_test = einops.rearrange(y_train, 'b o -> b 1 o'), einops.rearrange(y_val, 'b o -> b 1 o'), einops.rearrange(y_test, 'b o -> b 1 o')

    def validate(model, val_x, val_y) -> tuple[float, float, torch.Tensor]:
        '''Run validation on model using given validation X and y.
        Returns a tuple containing RMSE loss in degC, MAE loss in degC, and actual predicted values as a torch tensor respectively'''
        model.eval()
        with torch.no_grad():
            predictions = model(val_x)
            c_rmse = RMSELoss()
            c_mae = torch.nn.L1Loss()
            val_mse = c_rmse(model(val_x), val_y).item()
            val_mae = c_mae(model(val_x), val_y).item()
        return (val_mse, val_mae, predictions)

    
    def test(model, test_x, test_y) -> tuple[float, float, torch.Tensor]:
        '''Run test on model using given test X and y.
        Returns a tuple containing RMSE loss in degC, MAE loss in degC, and actual predicted values as a torch tensor respectively'''
        model.eval()
        with torch.no_grad():
            predictions = model(test_x)
            c_rmse = RMSELoss()
            c_mae = torch.nn.L1Loss()
            test_mse = c_rmse(model(test_x), test_y).item()
            test_mae = c_mae(model(test_x), test_y).item()
        return (test_mse, test_mae, predictions)

    # flatten along day entries + features axis (144*12)
    X_train_mlp, X_val_mlp, X_test_mlp = einops.rearrange(X_train, 'd e f -> d (e f)').to(device), einops.rearrange(X_val, 'd e f -> d (e f)').to(device), einops.rearrange(X_test, 'd e f -> d (e f)').to(device)

    save_dir = Path("models/saved")
    save_dir.mkdir(parents=True, exist_ok=True)

    # initialize models
    smlp = StandardMLP(144*12, 16, 2).to(device)
    setn = SETN(12, 96, 384, 4, 192, 2).to(device)
    ccnn = CustomCNN(144, 12, 8, 2).to(device)
    cetn = CETN(12, 96, 384, 4, 192, 2).to(device)

    if pre_trained:
        smlp.load_state_dict(torch.load(save_dir / "smlp_weights.pth", weights_only=True))
        setn.load_state_dict(torch.load(save_dir / "setn_weights.pth", weights_only=True))
        ccnn.load_state_dict(torch.load(save_dir / "ccnn_weights.pth", weights_only=True))
        cetn.load_state_dict(torch.load(save_dir / "cetn_weights.pth", weights_only=True))

    
    if not pre_trained:
        # train models
        # we only have ~2000 training examples, so have to be very careful of overfitting, especially with transformers
        smlp_train_error, unused, smlp_val_error, unused = train(200, smlp, X_train_mlp, y_train, scaler=None, opt_method=2, validation_X=X_val_mlp, validation_y=y_val, diagnostics=True)

        setn_train_error, unused, setn_val_error, unused = train(100, setn, X_train, y_train, scaler=None, opt_method=2, validation_X=X_val, validation_y=y_val, diagnostics=True, lr=0.002)

        ccnn_train_error, unused, ccnn_val_error, unused = train(200, ccnn, X_train, y_train, scaler=None, opt_method=2, validation_X=X_val, validation_y=y_val, diagnostics=True, lr=0.035)

        cetn_train_error, unused, cetn_val_error, unused = train(100, cetn, X_train, y_train, scaler=None, opt_method=2, validation_X=X_val, validation_y=y_val, diagnostics=True, lr=0.002)

        # save models (as sets of parameters/weights)
        
        torch.save(smlp.state_dict(), save_dir / "smlp_weights.pth")
        torch.save(setn.state_dict(), save_dir / "setn_weights.pth")
        torch.save(ccnn.state_dict(), save_dir / "ccnn_weights.pth")
        torch.save(cetn.state_dict(), save_dir / "cetn_weights.pth")

        smlp_train_error = torch.stack(smlp_train_error).detach().cpu()
        smlp_val_error = torch.stack(smlp_val_error).detach().cpu()

        setn_train_error = torch.stack(setn_train_error).detach().cpu()
        setn_val_error = torch.stack(setn_val_error).detach().cpu()

        ccnn_train_error = torch.stack(ccnn_train_error).detach().cpu()
        ccnn_val_error= torch.stack(ccnn_val_error).detach().cpu()

        cetn_train_error = torch.stack(cetn_train_error).detach().cpu()
        cetn_val_error= torch.stack(cetn_val_error).detach().cpu()


        plt.figure(1)
        epochs_axis_smlp = np.arange(0, 200)
        plt.plot(epochs_axis_smlp, smlp_train_error, color='blue')
        plt.plot(epochs_axis_smlp, smlp_val_error, color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('RMSE Loss (degC)')
        plt.title('SMLP RMSE Over Time')
        

        plt.figure(2)
        epochs_axis_setn = np.arange(0, 100)
        plt.plot(epochs_axis_setn, setn_train_error, color='blue')
        plt.plot(epochs_axis_setn, setn_val_error, color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('RMSE Loss (degC)')
        plt.title('SETN RMSE Over Time')


        plt.figure(3)
        epochs_axis_ccnn = np.arange(0, 200)
        plt.plot(epochs_axis_ccnn, ccnn_train_error, color='blue')
        plt.plot(epochs_axis_ccnn, ccnn_val_error, color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('RMSE Loss (degC)')
        plt.title('CCNN RMSE Over Time')

        
        plt.figure(4)
        epochs_axis_cetn = np.arange(0, 100)
        plt.plot(epochs_axis_cetn, cetn_train_error, color='blue')
        plt.plot(epochs_axis_cetn, cetn_val_error, color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('RMSE Loss (degC)')
        plt.title('CETN RMSE Over Time')

        plt.show()
        ## TODO DO NOT TEST YET! CHECK VALIDATION RESULTS AND TWEAK MODELS AS NEEDED FIRST.
    
    if do_test:
        # test models, and print training, validation, and test reults to console. Also stores actual predictions for use if needed (though they are unused
        # in the current implementation)
        smlp_test_rmse, smlp_test_mae, smlp_preds = test(smlp, X_test_mlp, y_test)
        setn_test_rmse, setn_test_mae, setn_preds = test(setn, X_test, y_test)
        ccnn_test_rmse, ccnn_test_mae, ccnn_preds = test(ccnn, X_test, y_test)
        cetn_test_rmse, cetn_test_mae, cetn_preds = test(cetn, X_test, y_test)

        smlp_train_rmse, smlp_train_mae, smlp_preds_train = test(smlp, X_train_mlp, y_train)
        setn_train_rmse, setn_train_mae, setn_preds_train = test(setn, X_train, y_train)
        ccnn_train_rmse, ccnn_train_mae, ccnn_preds_train = test(ccnn, X_train, y_train)
        cetn_train_rmse, cetn_train_mae, cetn_preds_train = test(cetn, X_train, y_train)

        smlp_val_rmse, smlp_val_mae, smlp_preds_val = test(smlp, X_val_mlp, y_val)
        setn_val_rmse, setn_val_mae, setn_preds_val = test(setn, X_val, y_val)
        ccnn_val_rmse, ccnn_val_mae, ccnn_preds_val = test(ccnn, X_val, y_val)
        cetn_val_rmse, cetn_val_mae, cetn_preds_val = test(cetn, X_val, y_val)

        print(f'SMLP Train RMSE: {smlp_train_rmse} degC\nSMLP Train MAE: {smlp_train_mae} degC\n')
        print(f'SETN Train RMSE: {setn_train_rmse} degC\nSETN Train MAE: {setn_train_mae} degC\n')
        print(f'CCNN Train RMSE: {ccnn_train_rmse} degC\nCCNN Train MAE: {ccnn_train_mae} degC\n')
        print(f'CETN Train RMSE: {cetn_train_rmse} degC\nCETN Train MAE: {cetn_train_mae} degC\n')

        print(f'SMLP Validation RMSE: {smlp_val_rmse} degC\nSMLP Validation MAE: {smlp_val_mae} degC\n')
        print(f'SETN Validation RMSE: {setn_val_rmse} degC\nSETN Validation MAE: {setn_val_mae} degC\n')
        print(f'CCNN Validation RMSE: {ccnn_val_rmse} degC\nCCNN Validation MAE: {ccnn_val_mae} degC\n')
        print(f'CETN Validation RMSE: {cetn_val_rmse} degC\nCETN Validation MAE: {cetn_val_mae} degC\n')

        print(f'SMLP Test RMSE: {smlp_test_rmse} degC\nSMLP Test MAE: {smlp_test_mae} degC\n')
        print(f'SETN Test RMSE: {setn_test_rmse} degC\nSETN Test MAE: {setn_test_mae} degC\n')
        print(f'CCNN Test RMSE: {ccnn_test_rmse} degC\nCCNN Test MAE: {ccnn_test_mae} degC\n')
        print(f'CETN Test RMSE: {cetn_test_rmse} degC\nCETN Test MAE: {cetn_test_mae} degC\n')


    
if __name__ == "__main__":
    main()