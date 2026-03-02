import pandas as pd
import os

target_files = [
    'sms-call-internet-mi-2013-11-08.csv',
    'sms-call-internet-mi-2013-11-09.csv',
    'sms-call-internet-mi-2013-11-10.csv'
]

# 저장할 폴더 설정
output_dir = 'processed_data'
# 폴더가 없으면 새로 생성 (exist_ok=True: 이미 있으면 에러 없이 넘어감)
os.makedirs(output_dir, exist_ok=True)
print(f"{output_dir} 폴더 준비 완료")

for file_name in target_files:
    # 파일이 실제로 있는지 확인
    if not os.path.exists(file_name):
        print(f"'{file_name}' 파일이 없으므로 넘어감.")
        continue

    print(f"처리 중: {file_name} ...")

    # 파일 불러오기
    # low_memory=False: 대용량 파일 경고 방지
    df = pd.read_csv(file_name, header=0, low_memory=False)

    # 시간 변환 (Unix Timestamp -> datetime)
    df['datetime'] = pd.to_datetime(df['datetime'], unit='ms')

    # 이탈리아 시간(CET)으로 변경 (+1시간)
    # 원본(UTC) 23:00 -> 이탈리아 00:00 (다음날)
    df['datetime'] = df['datetime'] + pd.Timedelta(hours=1)

    # 1시간 단위로 묶기 (Floor)
    # 10분, 20분 단위 데이터를 정각(00분)으로 내림 처리
    df['datetime'] = df['datetime'].dt.floor('h')

    # 데이터 집계 (Sum)
    # 같은 시간, 같은 구역, 같은 국가끼리 값을 모두 더함
    traffic_cols = ['smsin', 'smsout', 'callin', 'callout', 'internet']
    df_hourly = df.groupby(['datetime', 'CellID', 'countrycode'])[traffic_cols].sum(min_count=1).reset_index()

    # 소수점 4째 자리 반올림
    df_hourly[traffic_cols] = df_hourly[traffic_cols].round(4)

    # 00:00:00이 보이게 포맷 고정
    # datetime 객체를 문자열(String)로 바꿔서 저장하면 엑셀에서도 00:00:00이 사라지지 않음.
    df_hourly['datetime'] = df_hourly['datetime'].dt.strftime('%Y-%m-%d %H:%M:%S')

    # 컬럼 순서 및 정렬 정리
    df_hourly = df_hourly[['datetime', 'CellID', 'countrycode', 'smsin', 'smsout', 'callin', 'callout', 'internet']]
    df_hourly = df_hourly.sort_values(by=['datetime', 'CellID', 'countrycode'])

    # 파일명 합침
    new_filename = file_name.replace('.csv', '_hourly_formatted.csv')
    output_path = os.path.join(output_dir, new_filename)

    # 파일 저장
    df_hourly.to_csv(output_path, index=False)

    print(f"변환 완료 {output_path}.")
    print("\n--- 결과 미리보기 ---")
    print(df_hourly.head())

    # 데이터 개수 확인
    print(f"\n총 행 개수: {df_hourly.shape[0]} 개")

    print("\n--- 데이터 정보 요약 ---")
    df.info()