import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from ml.dataset import build_data_windows
from ml.dataset import WifiDataset
from ml.model import network


# HELPER FUNCTIONS 
def train(model, train_loader, val_loader, epochs, seed, loss_of):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    for epoch in range(1, epochs + 1):
        mse_train = 0
        model.train() # switch the model to training mode
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_of(model(xb), yb)
            loss.backward()
            optimizer.step()
            mse_train += loss.item()

        print(f"Epoch {epoch}: Train RMSE = {np.sqrt(mse_train):.4f}")

    return mse_train     


def validate(model, val_loader, loss_fn):
    model.eval() # switch the model to evaluation mode
    total_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            total_loss += loss_fn(model(xb), yb).item() # sum the squared losses

        avg_mse = total_loss / len(val_loader) # MEAN SQUARED ERROR
    
    return np.sqrt(avg_mse) # ROOT MEAN SQUARED ERROR


if __name__ == "__main__":

    # Build the Pytorch Dataset
    X, y = build_data_windows()

    # Define split sizes (e.g., 80% train, 20% val)
    split_idx = int(0.8 * len(X))

    # split the data into training and validation splits
    x_train = X[:split_idx]
    y_train = y[:split_idx]
    x_val = X[split_idx:]
    y_val = y[split_idx:]

    # Create tensor datasets (WifiDataset) from the two arrays
    train_dataset = WifiDataset(x_train, y_train)
    val_dataset = WifiDataset(x_val, y_val)

    # Wrap each split in its own DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    print(f"train_loader: {train_loader.dataset, len(train_loader)}")
    print(f"val_loader: {val_loader.dataset, len(val_loader)}")

    # initalize the model
    cnn1d_model = network()

    # train and validate the model
    loss_fn = nn.MSELoss() # To see how far off the predicted coordinates are from the actual coordinates

    train_mse = train(cnn1d_model, train_loader, val_loader, 25, seed=42, loss_of=loss_fn)
    rmse_value = validate(cnn1d_model, val_loader, loss_fn)
    
    print(train_mse)
    print(rmse_value)


