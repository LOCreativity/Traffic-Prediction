import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

DATA_DIR = './processed_data_final'
MODEL_PATH = './experiment_results/best_H64_L3.pth' # 모델 중 최우수 모델
ANALYSIS_DIR = './analysis_results'

if not os.path.exists(ANALYSIS_DIR): os.makedirs(ANALYSIS_DIR)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 하이퍼파라미터 (최우수 모델 설정값)
HIDDEN_SIZE = 64
NUM_LAYERS = 3

# 데이터 로드 및 정규화
X_raw = torch.load(f"{DATA_DIR}/X_input_168.pt")
y_raw = torch.load(f"{DATA_DIR}/y_output_24.pt")

scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y_raw.numpy().reshape(-1, 1)).reshape(y_raw.shape)
# X는 인퍼런스용이므로 스케일링만 진행
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X_raw.numpy().reshape(-1, 1)).reshape(X_raw.shape)

X_tensor = torch.FloatTensor(X_scaled)
y_tensor = torch.FloatTensor(y_scaled)

# 검증 데이터셋 (마지막 5개 샘플)
val_indices = range(len(X_tensor) - 5, len(X_tensor))
val_loader = DataLoader(Subset(TensorDataset(X_tensor, y_tensor), val_indices), batch_size=1)

# 모델 정의 및 가중치 로드
class TrafficLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=3, output_size=24):
        super(TrafficLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = TrafficLSTM(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# 인퍼런스 실행
print("최적 모델을 이용한 인퍼런스 시작")
all_preds = []
all_targets = []

with torch.no_grad():
    for data, target in val_loader:
        data = data.to(device)
        output = model(data)
        all_preds.append(output.cpu().numpy())
        all_targets.append(target.squeeze(-1).cpu().numpy())

# 역정규화 (실제 트래픽 수치로 복원)
preds_inv = scaler_y.inverse_transform(np.concatenate(all_preds, axis=0))
targets_inv = scaler_y.inverse_transform(np.concatenate(all_targets, axis=0))

# 결과 시각화 및 잔차 분석
sample_idx = 0 # 첫 번째 검증 샘플
plt.figure(figsize=(12, 6))
plt.plot(targets_inv[sample_idx], label='Actual', marker='o', color='royalblue')
plt.plot(preds_inv[sample_idx], label='Predicted', marker='x', linestyle='--', color='darkorange')
plt.title(f"24-Hour Prediction Analysis (Cell 5161)", fontsize=14)
plt.ylabel('Traffic Volume')
plt.xlabel('Hours Ahead')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"{ANALYSIS_DIR}/best_model_comparision.png")

# 잔차(Residual) 계산
residuals = targets_inv - preds_inv
avg_residuals_per_hour = np.mean(residuals, axis=0)

plt.figure(figsize=(12, 4))
plt.bar(range(24), avg_residuals_per_hour, color='purple', alpha=0.6)
plt.axhline(0, color='black', lw=1)
plt.title('Average Residuals per Hour (Actual - Predicted)')
plt.ylabel('Error Value')
plt.xlabel('Hours Ahead')
plt.savefig(f"{ANALYSIS_DIR}/residual_analysis.png")

print(f"1. 비교 그래프 저장: {ANALYSIS_DIR}/best_model_comparison.png")
print(f"2. 잔차 분석 그래프 저장: {ANALYSIS_DIR}/residual_analysis.png")