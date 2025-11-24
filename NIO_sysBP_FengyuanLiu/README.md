# Neural Input Optimization (NIO) for Systolic Blood Pressure Prediction

This project implements **Neural Input Optimization (NIO)** on a health dataset to explore how adjusting input health parameters can influence a neural network’s prediction of **systolic blood pressure (sysBP)**. This work is based on the class project requirements for our Machine Learning course.

---

## 📌 Project Overview

The project consists of:

1. **Baseline Regression Model (PyTorch MLP)**
   - Predicts systolic blood pressure (sysBP) from health-related input features.
   - Trained with multiple random seeds for stable performance estimation.

2. **Neural Input Optimization (NIO)**
   - The model’s weights are frozen.
   - A patient's health parameters become the variables to optimize.
   - NIO adjusts these parameters so the model predicts a *desired* sysBP value (e.g., **120 mmHg**).

3. **Constraints**
   - Ensures that optimized health parameters remain physiologically realistic.
   - Examples:
     - BMI ≥ 15  
     - glucose ≥ 40  
     - cigsPerDay ≥ 0  
     - heartRate ≥ 40  
     - totChol ≥ 80  

---

## 📂 File Structure

NOIML/
│
├── baseline_sysbp_pytorch.py # Baseline regression model
├── nio_optimize_sysbp.py # NIO optimization implementation
├── Hypertension-risk-model-main.csv # Dataset
└── README.md # Project documentation

yaml
Copy code

---

## 📊 Dataset

We use the **Hypertension Risk Model Dataset** (CSV), which contains health metrics such as:

- age
- BMI  
- total cholesterol  
- blood pressure  
- heart rate  
- glucose  
- smoking behavior  
- diabetes & medication indicators  

Target variable: **sysBP (systolic blood pressure)**.

The dataset is cleaned by removing missing values.  
80% is used for training, 20% for testing.

---

## 🧠 Baseline Model

We train a **two-layer MLP regression model** with ReLU activations.

- Input dimension: number of health features  
- Hidden size: 64  
- Loss: MSE  
- Optimizer: Adam (lr=1e-3)  
- Epochs: 50  
- Batch size: 64  

We train with **5 random seeds**, recording:
- RMSE  
- MAE  
- R²  

Typical performance:

RMSE ≈ 12.5
MAE ≈ 9.3
R² ≈ 0.70

yaml
Copy code

---

## 🔧 Neural Input Optimization (NIO)

After training:

1. Freeze all model parameters  
2. Select **one random patient** from the test set  
3. Convert the patient's input vector into a trainable tensor  
4. Define target sysBP (e.g., 120 mmHg)  
5. Optimize the input vector using Adam to minimize:

L = (model(x) – target)^2

λ1 * ||x – x0||^2

λ2 * constraint_penalty(x)

yaml
Copy code

6. Convert optimized standardized inputs back to original health values  
7. Compare original vs optimized features  

---

## 🚀 How to Run

### 1️⃣ Train the baseline model
```bash
py baseline_sysbp_pytorch.py
2️⃣ Run NIO optimization on a random patient
bash
Copy code
py nio_optimize_sysbp.py
✅ Example NIO Result
Initial predicted sysBP: 122.43
Final optimized prediction: 120.00

Selected optimized features:

Feature	Before	After
BMI	21.03	21.23
totChol	232.00	221.45
glucose	58.00	59.09
cigsPerDay	20.00	19.65
heartRate	80.00	79.49
age	64.00	63.94

NIO produced realistic and interpretable adjustments, mainly lowering cholesterol, slightly reducing smoking, and improving heart rate—small changes that collectively lower predicted systolic blood pressure.

📈 Key Findings
NIO successfully converges to the target value (120 mmHg) within 100–200 steps.

The optimized health parameters remain physiologically reasonable due to constraint penalties.

The system demonstrates how NIO can be used to simulate “health intervention scenarios.”

This approach generalizes to any regression task where inputs can be optimized toward a desired outcome.

🧩 Future Work
Run NIO on multiple patients and analyze patterns.

Compare NIO with vs without constraints.

Test different target systBP values (e.g., 110, 130).

Explore more advanced architectures (e.g., attention-based regressors).

👥 Contributors
Fengyuan Liu

📜 License
This project is for academic use only.v