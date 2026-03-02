import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 환경 설정
DATA_DIR = './processed_data_final'
MODEL_DIR = './experiment_results'
BATCH_SIZE = 16 # 한 번에 16개 샘플씩 학습
# HIDDEN_SIZE = 64 # LSTM 은닉 노드 개수
# NUM_LAYERS = 2 # LSTM 층 개수
LEARNING_RATE = 0.001
EPOCHS = 300 # 훈련 데이터셋 학습 횟수
PATIENCE = 30 # 30 에포크 동안 개선이 없으면 조기 종료

if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 실험할 하이퍼파라미터 조합 정의
# HIDDEN_SIZE (64 vs 128), NUM_LAYERS (2 vs 3)
experiment_configs = [
    {'hidden': 64, 'layers' : 2, 'name': 'H64_L2'},
    {'hidden': 128, 'layers' : 2, 'name': 'H128_L2'},
    {'hidden': 64, 'layers' : 3, 'name': 'H64_L3'},
    {'hidden': 128, 'layers' : 3, 'name': 'H128_L3'}
]

# 데이터 로드 및 분할 (Train/Val Split)
X_data = torch.load(f"{DATA_DIR}/X_input_168.pt")
y_data = torch.load(f"{DATA_DIR}/y_output_24.pt")

# 데이터 로드 직후 통계 확인
print(f"--- 정규화 전 데이터 범위 ---")
print(f"X_data range: {X_data.min().item():.4f} ~ {X_data.max().item():.4f}")
print(f"y_data range: {y_data.min().item():.4f} ~ {y_data.max().item():.4f}")

# 데이터 정규화 (MinMaxScaler)
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# X_data 정규화: (N, M, 1) -> (N*M, 1) 변환 후 스케일링
X_data_reshaped = X_data.numpy().reshape(-1, 1)
X_scaled = scaler_X.fit_transform(X_data_reshaped).reshape(X_data.shape)
X_data = torch.FloatTensor(X_scaled)

# y_data 정규화
y_data_reshaped = y_data.numpy().reshape(-1, 1)
y_scaled = scaler_y.fit_transform(y_data_reshaped).reshape(y_data.shape)
y_data = torch.FloatTensor(y_scaled)

print("\n데이터 정규화 및 실험 준비 완료")

# 데이터셋 생성 및 분할
full_dataset = TensorDataset(X_data, y_data)

# 마지막 5개를 검증용으로 사용
val_size = 5
train_size = len(full_dataset) - val_size

train_dataset = Subset(full_dataset, range(train_size))
val_dataset = Subset(full_dataset, range(train_size, len(full_dataset)))

# 데이터 로더 생성 (Shuffle=True: 데이터를 섞어서 공부시킴)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# LSTM 모델 정의
class TrafficLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=24):
        super(TrafficLSTM, self).__init__()

        # LSTM Layer
        # batch_first=True: 입력 데이터 순서가 (Batch, Time, Feature)임
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        # Fully Connected Layer (마지막에 24개 값을 예측)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # LSTM 실행
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# 성능 지표 계산 함수
def calculate_metrics(y_true, y_pred):
    # 실제 수치로 계산하기 위해 역변환 필요 (외부에서 처리 후 전달)
    mse = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    # MAPE 계산 (0으로 나누는 것 방지)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    return rmse, mae, mape

all_results = []

for config in experiment_configs:
    h_size = config['hidden']
    l_size = config['layers']
    model_name = config['name']

    print(f"\n실험 진행 중: {model_name} (Hidden: {h_size}, Layers: {l_size})")

    # 모델 초기화
    model = TrafficLSTM(hidden_size=h_size, num_layers=l_size).to(device)

    # 학습 준비 (Loss & Optimizer)
    criterion = nn.MSELoss() # 손실함수: 평균 제곱 오차 (예측값과 실제값 차이의 제곱)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # 최적화: Adam

    best_val_loss = float('inf')  # 최고 성능(최저 손실) 기록용
    early_stop_counter = 0  # 성능 미개선 에포크 카운터
    # 학습 및 검증 루프
    train_losses = []
    val_losses = []


    for epoch in range(EPOCHS):
        # 학습 단계
        model.train()  # 모델을 학습 모드로 전환
        batch_losses = []
        for data, target in train_loader:
            # 데이터를 CPU/GPU로 이동
            data, target = data.to(device), target.squeeze(-1).to(device)

            # 예측 (Forward)
            output = model(data)

            # 오차 계산
            loss = criterion(output, target)

            # 역전파 및 가중치 갱신
            optimizer.zero_grad() # 이전 기울기 초기화
            loss.backward() # 기울기 계산
            optimizer.step() # 가중치 수정
            batch_losses.append(loss.item())

        avg_train_loss = np.mean(batch_losses)
        train_losses.append(avg_train_loss)

        # 검증 단계
        model.eval()
        batch_val_losses = []
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.squeeze(-1).to(device)
                v_loss = criterion(model(data), target)
                batch_val_losses.append(v_loss.item())

        avg_val_loss = np.mean(batch_val_losses)
        val_losses.append(avg_val_loss)

        # Early Stopping 및 모델 저장 로직
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # 가장 좋은 모델 저장 (가중치만 저장)
            torch.save(model.state_dict(), f"{MODEL_DIR}/best_{model_name}.pth")
            early_stop_counter = 0 # 카운터 초기화
        else:
            early_stop_counter += 1

        # 조기 종료 체크
        if early_stop_counter >= PATIENCE:
            print(f"\nEarly Stopping at epoch {epoch+1}. Best Val Loss: {best_val_loss:.6f}")
            break

    # 최적 모델 로드 및 종합 성능 평가
    model.load_state_dict(torch.load(f"{MODEL_DIR}/best_{model_name}.pth"))
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device)
            output = model(data)
            all_preds.append(output.cpu().numpy())
            all_targets.append(target.squeeze(-1).cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # 실제 수치로 역변환하여 정확한 지표 계산
    all_preds_inv = scaler_y.inverse_transform(all_preds)
    all_targets_inv = scaler_y.inverse_transform(all_targets)

    rmse, mae, mape = calculate_metrics(all_targets_inv, all_preds_inv)

    # 결과 저장
    all_results.append({
        'Model': model_name,
        'Hidden': h_size,
        'Layers': l_size,
        'Val_MSE_Loss': best_val_loss,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE(%)': mape
    })

    # 학습 곡선 저장 (각 모델별)
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title(f'Loss Curve - {model_name}')
    plt.legend()
    plt.savefig(f"{MODEL_DIR}/loss_{model_name}.png")
    plt.close()

# 최종 결과 분석 리포트 출력
df_results = pd.DataFrame(all_results)
df_results = df_results.sort_values(by='RMSE') # RMSE 기준 오름차순 정렬

print("\n하이퍼파라미터 실험 및 성능 지표 종합 결과")
print(df_results.to_string(index=False))

# CSV로 결과 저장
df_results.to_csv(f"{MODEL_DIR}/final_experiment_report.csv", index=False)

# 가장 좋은 모델 시각화
best_model_info = df_results.iloc[0]
print(f"\n 최우수 모델 선정: {best_model_info['Model']}")
print(f"RMSE: {best_model_info['RMSE']:.4f}, MAPE: {best_model_info['MAPE(%)']:.2f}%")