import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import glob
import os
from sklearn.preprocessing import MinMaxScaler

# 환경 설정 (Configuration)
FILE_PATTERN = 'processed_data/sms-call-internet-mi-2013-11-*.csv'
SAVE_DIR = './processed_data_final'

# 프로젝트 미션 설정
WINDOW_SIZE = 168 # 과거 7일 (168시간)
PREDICT_SIZE = 24 # 미래 1일 (24시간)

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# 여러 파일 통합 로드 (11/01 ~ 11/10)
print("10일치 데이터 통합 중...")
file_list = sorted(glob.glob(FILE_PATTERN))

if not file_list:
    print(f"[오류] {FILE_PATTERN} 패턴에 맞는 파일이 없음. 파일 위치 확인.")
    exit()

all_df = []
for file in file_list:
    print(f"-> 읽는 중: {file}")
    temp_df = pd.read_csv(file, parse_dates=['datetime'])
    # 국가코드별로 나뉜 데이터를 시간/격자별로 합산
    agg_df = temp_df.groupby(['datetime', 'CellID'])['internet'].sum().reset_index()
    all_df.append(agg_df)

# 모든 날짜 데이터 하나로 합치기
df_total = pd.concat(all_df, axis=0).reset_index(drop=True)
print(f"-> 통합 완료. 총 행 수: {len(df_total)}")

# 타겟 격자(Top Cell) 추출 및 데이터 연속성 보정
# 10일간 전체 트래픽 합계가 가장 높은 Cell ID 선정
top_cell_id = df_total.groupby('CellID')['internet'].sum().idxmax()
print(f"\n타겟 격자 선정: {top_cell_id}")

df_target = df_total[df_total['CellID'] == top_cell_id].sort_values('datetime').copy()

# 시계열 데이터의 연속성을 보장하기 위해 1시간 단위로 재배열 (빈 시간은 0으로 채움)
df_target = df_target.set_index('datetime').resample('h').sum().fillna(0)
total_hours = len(df_target)
print(f"-> {top_cell_id}번 격자의 총 연속 데이터: {total_hours}시간")

# 최종 확인: 168 + 24 = 192시간 이상인지
if total_hours < (WINDOW_SIZE + PREDICT_SIZE):
    print(f"\n[오류] 데이터 부족. 현재 {total_hours}시간뿐. 최소 {WINDOW_SIZE +PREDICT_SIZE}시간 필요.")
    exit()

# 정규화 및 데이터 변환
print(f"\n 데이터 정규화 및 시퀀스 생성 중... (Window: {WINDOW_SIZE})")
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df_target[['internet']].values)

def create_multistep_sequences(data, window, predict):
    xs, ys = [], []
    # 슬라이딩 윈도우 방식으로 데이터 생성
    for i in range(len(data) - window - predict + 1):
        x = data[i : (i + window)]
        y = data[(i + window) : (i + window + predict)]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

X, y = create_multistep_sequences(scaled_data, WINDOW_SIZE, PREDICT_SIZE)

# 최종 텐서 저장
if len(X) > 0:
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    torch.save(X_tensor, f"{SAVE_DIR}/X_input_168.pt")
    torch.save(y_tensor, f"{SAVE_DIR}/y_output_24.pt")

    # 주말 시각화 리포트용 그래프 생성
    plt.figure(figsize=(15, 6))
    plt.plot(df_target.index, df_target['internet'], color='teal', label='Internet Traffic')
    plt.title(f"10-Day Traffic Pulse (Cell ID: {top_cell_id})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f"{SAVE_DIR}/10day_traffic_plot.png")

    print("\n=======================================")
    print(f"전처리 성공 (10일치 데이터 활용)")
    print(f"- 입력(X): {X_tensor.shape} (샘플수, 168시간, 1)")
    print(f"- 출력(y): {y_tensor.shape} (샘플수, 24시간, 1)")
    print(f"- 저장 완료: {SAVE_DIR}/")
    print("\n=======================================")
else:
    print("\n[오류] 데이터가 부족하여 시퀀스를 생성할 수 없음. 파일 내용 확인.")
