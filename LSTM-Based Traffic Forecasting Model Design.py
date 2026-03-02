import torch
import torch.nn as nn
import numpy as np

# 모델 아키텍처 설계
class TrafficLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(TrafficLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM 레이어 정의
        # batch_first=True이면 입력 데이터가 (batch, seq, feature) 형태여야 함
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        # 출력 레이어 (예측하고자 하는 시간 수만큼 출력)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 초기 Hidden State와 Cell State 설정 (보통 0으로 초기화)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM 통과
        out, _ = self.lstm(x, (h0, c0))

        # 마지막 타임스텝의 출력만 사용하여 미래 예측
        out = self.fc(out[:, -1, :])
        return out

# 구현 가능성 검토 (Hyper-parameters)

# 설정값
input_size = 1 # 인터넷 트래픽 양 하나만 입력으로 쓰면 1
hidden_size = 64 # 은닉 노드 수
num_layers = 2 # LSTM 층을 2단으로 쌓음 (Stacked LSTM)
window_size = 24 # 과거 24시간 데이터를 봄
output_size = 24 # 미래 24시간 데이터를 한꺼번에 예측 (Multi-step)

# 모델 생성 테스트
model = TrafficLSTM(input_size, hidden_size, num_layers, output_size)
print("---모델 구조 확인---")
print(model)

# 가상의 데이터로 입출력 테스트 (Batch_size = 16)
test_input = torch.randn(16, window_size, input_size) # (16, 24, 1)
test_output = model(test_input)

print(f"\n입력 형태: {test_input.shape} (Batch, Window, Feature)")
print(f"출력 형태: {test_output.shape} (Batch, Forecast_Steps)")

# 데이터 윈도잉(Windowing) 전략
def create_sequences(data, seq_length, forecast_length):
    """
    데이터를 LSTM 학습용 윈도우 형태로 자르는 함수 (개념 설계)
    data: 전체 트래픽 시계열 리스트
    seq_length: 과거를 볼 시간 (24)
    forecast_length: 미래를 예측할 시간 (24)
    """
    xs, ys = [], []
    for i in range(len(data) - seq_length - forecast_length):
        x = data[i:(i + seq_length)]
        y = data[(i + seq_length):(i + seq_length + forecast_length)]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)