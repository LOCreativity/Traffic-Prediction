import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 데이터 로드
file_path = './processed_data/sms-call-internet-mi-2013-11-01.csv'
df = pd.read_csv(file_path, parse_dates=['datetime'])

print("--- 데이터 기본 정보 ---")
print(df.info())
print("\n--- 상단 데이터 확인 ---")
print(df.head())

# [데이터 전처리 필수 단계]
# 이 데이터는 같은 시간(datetime), 같은 격자(CellID)라도
# 국가코드(countrycode)별로 행이 나뉘어 있는데
# 전체 트래픽을 예측하는 것이 목표이기에 이를 합쳐야 함.

print("\n국가별 데이터를 시간/격자별로 합계 계산 중...")
# 결측치는 0으로 채우고 합산
df_clean = df.groupby(['datetime', 'CellID'])['internet'].sum().reset_index()

# [가장 활발한 격자 찾기]
# 트래픽이 가장 많이 발생하는 도심지역 하나를 타겟으로 정함
top_cells = df_clean.groupby('CellID')['internet'].sum().sort_values(ascending=False).head(5)
print("\n--- 트래픽 상위 5개 격자(CellID) ---")
print(top_cells)

# 1위 격자 선택 (가장 학습 데이터가 풍부하고 패턴이 뚜렷함)
target_cell_id = top_cells.index[0]
target_df = df_clean[df_clean['CellID'] == target_cell_id].sort_values('datetime')

# 24시간동안 트래픽이 어떻게 변하는지 그래프로 표현
plt.figure(figsize=(12, 6))
plt.plot(target_df['datetime'], target_df['internet'], marker='o', color='teal')
plt.title(f'Internet Traffic Heartbeat - Cell ID: {target_cell_id}', fontsize=15)
plt.xlabel('Time', fontsize=12)
plt.ylabel('Traffic Amount', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

