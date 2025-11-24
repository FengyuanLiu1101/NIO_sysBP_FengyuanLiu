import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)

    if "Risk" in df.columns:
        df = df.drop(columns=["Risk"])

    target_col = "sysBP"
    df = df.dropna().reset_index(drop=True)

    y = df[target_col].values.astype(np.float32)
    X = df.drop(columns=[target_col])

    feature_names = list(X.columns)
    X = X.values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.from_numpy(X_train_scaled)
    y_train_tensor = torch.from_numpy(y_train).view(-1, 1)
    X_test_tensor = torch.from_numpy(X_test_scaled)
    y_test_tensor = torch.from_numpy(y_test).view(-1, 1)

    return (
        X_train_tensor,
        X_test_tensor,
        y_train_tensor,
        y_test_tensor,
        scaler,
        feature_names,
        X_test,
        y_test,
    )


def train_baseline(X_train, y_train, input_dim, device="cpu"):
    model = MLPRegressor(in_dim=input_dim, hidden_dim=64).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    num_samples = X_train.shape[0]
    batch_size = 64
    epochs = 50

    for epoch in range(1, epochs + 1):
        model.train()
        idx = torch.randperm(num_samples)
        X_train = X_train[idx]
        y_train = y_train[idx]

        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            xb = X_train[start:end]
            yb = y_train[start:end]

            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

    return model


def run_nio_on_random_patient(
    model,
    scaler,
    feature_names,
    X_test_scaled,
    X_test_orig,
    y_test_orig,
    device="cpu",
    target_sysbp: float = 120.0,
    num_steps: int = 500,
    lr: float = 0.05,
    lambda_l2: float = 0.01,
    lambda_constraints: float = 10.0,
):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    n_features = X_test_scaled.shape[1]
    means = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
    scales = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)

    idx = random.randint(0, X_test_scaled.shape[0] - 1)
    x0_scaled = X_test_scaled[idx]  # tensor
    y0_true = y_test_orig[idx]
    x0_orig_np = X_test_orig[idx]

    x = x0_scaled.clone().detach().to(device)
    x.requires_grad = True

    optimizer = optim.Adam([x], lr=lr)

    def get_index(name: str):
        return feature_names.index(name) if name in feature_names else None

    bmi_idx = get_index("BMI")
    chol_idx = get_index("totChol")
    gluc_idx = get_index("glucose")
    cigs_idx = get_index("cigsPerDay")
    hr_idx = get_index("heartRate")

    print("Chosen test sample index:", idx)
    print("True sysBP:", float(y0_true))

    with torch.no_grad():
        pred0 = model(x0_scaled.to(device).unsqueeze(0)).item()
    print("Initial model-predicted sysBP:", pred0)

    for step in range(1, num_steps + 1):
        optimizer.zero_grad()

        y_pred = model(x.unsqueeze(0))[0, 0]

        main_loss = (y_pred - target_sysbp) ** 2

        l2_loss = torch.mean((x - x0_scaled.to(device)) ** 2)

        x_orig = x * scales + means

        constraint_loss = 0.0

        if bmi_idx is not None:
            bmi = x_orig[bmi_idx]
            constraint_loss = constraint_loss + torch.relu(15.0 - bmi) ** 2

        if gluc_idx is not None:
            glucose = x_orig[gluc_idx]
            constraint_loss = constraint_loss + torch.relu(40.0 - glucose) ** 2

        if chol_idx is not None:
            chol = x_orig[chol_idx]
            constraint_loss = constraint_loss + torch.relu(80.0 - chol) ** 2

        if cigs_idx is not None:
            cigs = x_orig[cigs_idx]
            constraint_loss = constraint_loss + torch.relu(-cigs) ** 2

        if hr_idx is not None:
            hr = x_orig[hr_idx]
            constraint_loss = constraint_loss + torch.relu(40.0 - hr) ** 2

        loss = main_loss + lambda_l2 * l2_loss + lambda_constraints * constraint_loss

        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 1:
            print(
                f"Step {step:4d} | "
                f"Loss = {float(loss):.3f} | "
                f"Predicted sysBP = {float(y_pred):.3f}"
            )

    x_opt_scaled = x.detach()
    x0_scaled = x0_scaled.to(device)

    x0_orig = (x0_scaled * scales + means).cpu().numpy()
    x_opt_orig = (x_opt_scaled * scales + means).cpu().numpy()

    with torch.no_grad():
        pred_final = model(x_opt_scaled.unsqueeze(0))[0, 0].item()

    print("\n=== Optimization result ===")
    print("Target sysBP:", target_sysbp)
    print("True sysBP of this sample:", float(y0_true))
    print("Initial predicted sysBP:", pred0)
    print("Final   predicted sysBP:", pred_final)

    def safe_get(name, arr, idx):
        if name in feature_names:
            return arr[feature_names.index(name)]
        return None

    print("\nSelected features (original vs optimized):")
    for feat in ["BMI", "totChol", "glucose", "cigsPerDay", "heartRate", "age"]:
        if feat in feature_names:
            i = feature_names.index(feat)
            v0 = x0_orig[i]
            v1 = x_opt_orig[i]
            print(f"{feat:10s}: {v0:8.3f}  ->  {v1:8.3f}")

    print("\nFull original feature vector:")
    for name, v in zip(feature_names, x0_orig):
        print(f"{name:10s}: {v:8.3f}")

    print("\nFull optimized feature vector:")
    for name, v in zip(feature_names, x_opt_orig):
        print(f"{name:10s}: {v:8.3f}")


def main():
    set_seed(42)
    csv_path = "Hypertension-risk-model-main.csv"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler,
        feature_names,
        X_test_orig,
        y_test_orig,
    ) = load_data(csv_path)

    input_dim = X_train_scaled.shape[1]
    model = train_baseline(X_train_scaled, y_train, input_dim, device=device)

    run_nio_on_random_patient(
        model=model,
        scaler=scaler,
        feature_names=feature_names,
        X_test_scaled=X_test_scaled.to(device),
        X_test_orig=X_test_orig,
        y_test_orig=y_test_orig,
        device=device,
        target_sysbp=120.0,
        num_steps=500,
        lr=0.05,
        lambda_l2=0.01,
        lambda_constraints=10.0,
    )


if __name__ == "__main__":
    main()
