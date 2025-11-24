import os
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_sysbp_dataset(csv_path: str):
    df = pd.read_csv(csv_path)

    if "Risk" in df.columns:
        df = df.drop(columns=["Risk"])

    target = "sysBP"
    df = df.dropna().reset_index(drop=True)

    y = df[target].values.astype(np.float32)
    X = df.drop(columns=[target]).values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = torch.from_numpy(X_train)
    y_train = torch.from_numpy(y_train).view(-1, 1)
    X_test = torch.from_numpy(X_test)
    y_test = torch.from_numpy(y_test).view(-1, 1)

    return X_train, X_test, y_train, y_test, scaler


class MLPRegressor(nn.Module):
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)


def train_one_run(X_train, y_train, X_test, y_test,
                   seed=42, hidden_dim=64, lr=1e-3,
                   batch_size=64, epochs=50, device="cpu"):
    set_seed(seed)

    n_features = X_train.shape[1]
    model = MLPRegressor(n_features, hidden_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    n = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        model.train()
        idx = torch.randperm(n)
        X_train = X_train[idx]
        y_train = y_train[idx]

        for start in range(0, n, batch_size):
            end = start + batch_size
            xb = X_train[start:end]
            yb = y_train[start:end]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).cpu().numpy().ravel()
        true = y_test.cpu().numpy().ravel()

    mse = mean_squared_error(true, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true, preds)
    r2 = r2_score(true, preds)

    return model, {"rmse": rmse, "mae": mae, "r2": r2}


def main():
    csv_path = "Hypertension-risk-model-main.csv"


    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    X_train, X_test, y_train, y_test, scaler = load_sysbp_dataset(csv_path)

    seeds = [0, 1, 2, 3, 4]
    results = []

    for s in seeds:
        model, metrics = train_one_run(
            X_train, y_train, X_test, y_test,
            seed=s, hidden_dim=64, lr=1e-3,
            batch_size=64, epochs=50, device=device
        )
        print(f"Seed {s}: {metrics}")
        results.append(metrics)

    rmse = np.mean([m["rmse"] for m in results])
    mae = np.mean([m["mae"] for m in results])
    r2 = np.mean([m["r2"] for m in results])

    print("\nAveraged results:")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R2:   {r2:.3f}")


if __name__ == "__main__":
    main()
