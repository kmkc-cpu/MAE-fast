import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shutil
import plotly.express as px
from io import BytesIO
from sklearn.ensemble import RandomForestRegressor

# --- 1. 기본 설정 및 폴더 준비 ---
REPO_DIR = "training_repo"
MODEL_PATH = "odor_model.pkl"

if not os.path.exists(REPO_DIR):
    os.makedirs(REPO_DIR)

# 페이지 설정
st.set_page_config(page_title="SK하이닉스 AI 악취 분석 시스템", layout="wide")

# --- 2. 인쇄 시 스타일 최적화 ---
st.markdown("""
    <style>
    @media print {
        [data-testid="stSidebar"], .stButton, .stFileUploader, .stSelectbox, .stDownloadButton {
            display: none !important;
        }
        .main .block-container {
            padding-top: 1rem !important;
            max-width: 100% !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

def preprocess_df(df):
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

# 사이드바 메뉴
st.sidebar.title("🏢 SK하이닉스 AI")
menu = st.sidebar.selectbox("메뉴 선택", ["🔍 실시간 분석 & 예측", "📊 다중 시료 정밀 비교", "🧠 AI 모델 관리 & 학습"])

st.title("👃 AI 누적 학습형 악취 분석 플랫폼")

# --- 메뉴 1: 실시간 분석 & 예측 ---
if menu == "🔍 실시간 분석 & 예측":
    st.header("시료 단일 판독")
    if not os.path.exists(MODEL_PATH):
        st.error("학습된 AI 모델이 없습니다. 모델 관리 메뉴에서 학습을 먼저 진행해 주세요.")
    else:
        uploaded_file = st.file_uploader("분석할 엑셀 파일을 업로드하세요", type=['xlsx'])
        if uploaded_file:
            df = pd.read_excel(uploaded_file)
            df = preprocess_df(df)
            sensor_matrix = df.iloc[:180, 2:15].values
            
            if sensor_matrix.shape == (180, 13):
                if st.button("AI 분석 실행"):
                    model = joblib.load(MODEL_PATH)
                    pred = model.predict(sensor_matrix.flatten().reshape(1, -1))[0]
                    st.metric("AI 예측 복합악취 (OU)", f"{pred:.0f} OU")
                    st.line_chart(df.iloc[:180, 2:15])
            else:
                st.error("데이터 규격 오류 (180행 13열 필요)")

# --- 메뉴 2: 다중 시료 정밀 비교 (색상 구분 강화) ---
elif menu == "📊 다중 시료 정밀 비교":
    st.header("🔬 기기별/시점별 악취 지문 정밀 대조")
    if not os.path.exists(MODEL_PATH):
        st.error("학습된 모델이 없습니다.")
        st.stop()

    files = st.file_uploader("분석할 파일들을 선택하세요 (기기별 파일명이 다르게 설정)", type=['xlsx'], accept_multiple_files=True)
    
    if files:
        model = joblib.load(MODEL_PATH)
        all_ts_data = []
        summary_list = []

        for f in files:
            try:
                df = pd.read_excel(f)
                df = preprocess_df(df)
                
                # 고유 식별자 생성
                raw_name = df['samplename'].iloc[0] if 'samplename' in df.columns else "시료"
                file_id = f.name.split('.')[0]
                s_name = f"{raw_name} ({file_id})" 
                
                actual_ou = float(df['ou'].iloc[0]) if 'ou' in df.columns else None
                sensor_matrix = df.iloc[:180, 2:15].values
                
                if sensor_matrix.shape == (180, 13):
                    pred_ou = model.predict(sensor_matrix.flatten().reshape(1, -1))[0]
                    trace = df.iloc[:180, 2:15].copy()
                    trace['Time'] = range(len(trace))
                    trace['Sample'] = s_name
                    all_ts_data.append(trace)

                    accuracy = ""
                    if actual_ou and actual_ou > 0:
                        acc_val = max(0, 100 - (abs(actual_ou - pred_ou) / actual_ou * 100))
                        accuracy = f"{acc_val:.1f}%"

                    summary_list.append({
                        "분석 대상 (ID/기기)": s_name,
                        "실제 측정 OU": actual_ou if actual_ou is not None else "미측정",
                        "AI 예측 OU": round(pred_ou, 0),
                        "예측 정확도": accuracy,
                        "주요 센서": df.columns[2:15][np.argmax(sensor_matrix.sum(axis=0))].upper(),
                        "위험 등급": "🔴 고농도" if pred_ou > 1000 else ("🟠 주의" if pred_ou > 500 else "🟢 정상")
                    })
            except Exception as e:
                st.error(f"{f.name} 처리 중 오류: {e}")

        if summary_list:
            df_summary = pd.DataFrame(summary_list)
            df_compare = pd.concat(all_ts_data)

            st.subheader("📋 기기별/시료별 분석 결과 대조표")
            st.table(df_summary)

            col1, col2 = st.columns([1, 1])
            with col1:
                # 막대 그래프에도 뚜렷한 색상 대비 적용
                fig_bar = px.bar(df_summary, x="분석 대상 (ID/기기)", y="AI 예측 OU", color="분석 대상 (ID/기기)",
                                 text="AI 예측 OU", title="시료별 AI 예측 농도 비교",
                                 color_discrete_sequence=px.colors.qualitative.Bold)
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                sensors = [c for c in df_compare.columns if c not in ['Time', 'Sample']]
                selected_sensor = st.selectbox("정밀 분석 센서 선택", sensors)
                # [핵심] 선 그래프 색상 차별화 (px.colors.qualitative.Set1 사용)
                fig_line = px.line(df_compare, x='Time', y=selected_sensor, color='Sample', 
                                   title=f"[{selected_sensor.upper()}] 센서 지문 대조",
                                   color_discrete_sequence=px.colors.qualitative.Set1)
                fig_line.update_traces(line=dict(width=3)) # 선 두께를 살짝 두껍게 하여 가독성 향상
                st.plotly_chart(fig_line, use_container_width=True)

            st.subheader("🤖 AI 정밀 판독 보고서")
            highest_row = df_summary.loc[pd.to_numeric(df_summary['AI 예측 OU']).idxmax()]
            
            with st.expander("📄 데이터 기반 기차(器差) 및 오염 분석", expanded=True):
                st.markdown(f"### [1] 종합 비교 결과")
                st.write(f"현재 업로드된 시료 중 **`{highest_row['분석 대상 (ID/기기)']}`**의 감도가 가장 높게 분석되었습니다.")
                
                st.markdown(f"### [2] 기기별/시점별 지문 특징")
                for _, row in df_summary.iterrows():
                    sample_trace = df_compare[df_compare['Sample'] == row['분석 대상 (ID/기기)']]
                    peak_val = sample_trace[selected_sensor].max()
                    st.markdown(f"- **{row['분석 대상 (ID/기기)']}**: 예측 **{row['AI 예측 OU']} OU** / 주요 반응: `{row['주요 센서']}`")

                st.markdown(f"### [3] 분석 결론")
                st.write("기기별 센서 지문이 색상별로 구분되어 있으므로, 특정 기기에서 유독 튀는 패턴이 있는지 시각적으로 확인하시기 바랍니다.")
            
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df_summary.to_excel(writer, index=False)
                df_compare.to_excel(writer, index=False, sheet_name='전체지문데이터')
            st.download_button("📥 상세 리포트 Excel 다운로드", output.getvalue(), "AI_Final_Analysis.xlsx")

# --- 메뉴 3: AI 모델 관리 & 학습 ---
elif menu == "🧠 AI 모델 관리 & 학습":
    st.header("데이터 창고 및 누적 학습")
    new_files = st.file_uploader("신규 데이터를 창고에 추가", type=['xlsx'], accept_multiple_files=True)
    if new_files:
        for f in new_files:
            with open(os.path.join(REPO_DIR, f.name), "wb") as buffer:
                shutil.copyfileobj(f, buffer)
        st.success("데이터 저장 완료!")
        st.rerun()

    file_list = os.listdir(REPO_DIR)
    if file_list:
        if st.button("⚡ AI 누적 학습 시작"):
            X, y = [], []
            for f_name in file_list:
                try:
                    df = pd.read_excel(os.path.join(REPO_DIR, f_name))
                    df = preprocess_df(df)
                    if 'ou' in df.columns:
                        mat = df.iloc[:180, 2:15].values
                        if mat.shape == (180, 13):
                            X.append(mat.flatten()); y.append(float(df['ou'].iloc[0]))
                except: continue
            
            if len(X) >= 2:
                model = RandomForestRegressor(n_estimators=200, random_state=42)
                model.fit(np.array(X), np.array(y))
                joblib.dump(model, MODEL_PATH)
                st.balloons(); st.success("모델 업데이트 완료!")