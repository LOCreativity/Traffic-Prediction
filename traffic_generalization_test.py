import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from sklearn.preprocessing import MinMaxScaler

"""
환경 설정 및 데이터 준비
"""
# 전처리된 파일들이 있는 경로
RAW_DATA_PATTERN = 'processed_data/sms-call-internet-mi-2013-11-*.csv'
# 최우수 모델 가중치 경로
MODEL_PATH = './experiment_results/best_H64_L3.pth'
# 결과를 저장할 폴더
RESULT_DIR = './generalization_results'

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

WINDOW_SIZE = 168
PREDICT_SIZE = 24
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_top_cell_data(rank=2):
    # 트래픽 순위별 격자 데이터를 추출하는 함수 (2위, 3위 등)
    file_list = sorted(glob.glob(RAW_DATA_PATTERN))
    all_df = []

    print(f"데이터 파일 분석 중...")
    for f in file_list:
        temp = pd.read_csv(f, parse_dates=['datetime'])
        # 시간/격자별 합산
        agg = temp.groupby(['datetime', 'CellID'])['internet'].sum().reset_index()
        all_df.append(agg)

    df_total = pd.concat(all_df).reset_index(drop=True)
    # 전체 트래픽 합계 순위 계산
    top_list = df_total.groupby('CellID')['internet'].sum().sort_values(ascending=False)
    target_id = top_list.index[rank-1] # rank=2이면 2위 격자 선택

    print(f"대상 격자 선정 (순위 {rank}위): Cell {target_id}")

    df_target = df_total[df_total['CellID'] == target_id].sort_values('datetime')
    # 1시간 단위 리샘플링 및 결측치 보정
    df_target = df_target.set_index('datetime').resample('h').sum().fillna(0)
    return df_target, target_id

"""
격자 데이터 로드 및 텐서 변환
"""
target_df, target_cell_id = get_top_cell_data(rank=2)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(target_df[['internet']].values)

xs, ys = [], []
for i in range(len(scaled_data) - WINDOW_SIZE - PREDICT_SIZE + 1):
    xs.append(scaled_data[i : i + WINDOW_SIZE])
    ys.append(scaled_data[i + WINDOW_SIZE : i + WINDOW_SIZE + PREDICT_SIZE])

X_new = torch.FloatTensor(np.array(xs))
y_new = torch.FloatTensor(np.array(ys)).squeeze(-1)

# 학습용(40개)과 테스트용(남은 것)으로 분할
train_ds = TensorDataset(X_new[:40], y_new[:40])
test_ds = TensorDataset(X_new[40:], y_new[40:])
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1)

"""
모델 로드 및 Zero-shot 테스트
"""
class TrafficLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=3, output_size=24):
        super(TrafficLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# 모델 초기화 및 가중치 불러오기
model = TrafficLSTM().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
criterion = nn.MSELoss()

print("\n1. Zero-shot 테스트 (새로운 지역 테스트)")
model.eval()
zero_shot_loss = 0
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        zero_shot_loss += criterion(output, target).item()

avg_zero_shot = zero_shot_loss / len(test_loader)
print(f"-> Zero-shot MSE Loss: {avg_zero_shot:.6f}")

"""
Fine-tuning 실행
"""
print("\n2. Fine-tuning 시작 (추가 학습 20 epochs)")
# 기존보다 낮은 학습률로 학습
optimizer = optim.Adam(model.parameters(), lr=0.0005)
model.train()

for epoch in range(20):
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()

# Fine-tuning 후 성능 재측정
model.eval()
fine_tune_loss = 0
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        fine_tune_loss += criterion(model(data), target).item()

avg_fine_tune = fine_tune_loss / len(test_loader)
print(f"-> Fine-tuned MSE Loss: {avg_fine_tune:.6f}")

"""
결과 시각화 저장 
"""
print("\n3. 결과 비교 및 시각화 저장")
with torch.no_grad():
    # 마지막 테스트 샘플 하나 추출
    sample_data, sample_target = next(iter(test_loader))
    sample_data = sample_data.to(device)
    pred = model(sample_data).cpu().numpy()
    actual = sample_target.numpy()

# 실제 수치로 역변환
pred_inv = scaler.inverse_transform(pred)
actual_inv = scaler.inverse_transform(actual)

plt.figure(figsize=(12, 6))
plt.plot(actual_inv[0], label='Actual (New Cell)', marker='o', color='green')
plt.plot(pred_inv[0], label="Fine-tuned Prediction", marker='x', linestyle='--', color='red')
plt.title(f'Generalization Test: Cell {target_cell_id}')
plt.xlabel('Hours Ahead')
plt.ylabel('Traffic Volume')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"{RESULT_DIR}/generalization_comparision_{target_cell_id}.png")

print(f"결과 그래프: {RESULT_DIR}")