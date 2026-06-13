import streamlit as st
import pandas as pd
import joblib

# ----------------------------------------------------
# 페이지 설정
# ----------------------------------------------------

st.set_page_config(
    page_title="AI 전력 소비 패턴 분석",
    page_icon="💡",
    layout="centered"
)

# ----------------------------------------------------
# 모델 불러오기
# ----------------------------------------------------

model = joblib.load('power_consumption_kmeans.pkl')
scaler = joblib.load('power_consumption_scaler.pkl')

# ----------------------------------------------------
# 제목
# ----------------------------------------------------

st.title("💡 AI 전력 소비 패턴 분석")

st.caption(
    "K-Means 군집화를 이용한 가정 전력 소비 유형 분류"
)

st.divider()

# ----------------------------------------------------
# 사이드바
# ----------------------------------------------------

st.sidebar.header("📌 프로젝트 소개")

st.sidebar.write("""
**주제**

전력 소비 데이터를 K-Means 군집화하여  
가정의 전력 소비 패턴을 분석한다.
""")

st.sidebar.write("### 📊 모델 성능")

st.sidebar.success("최적 군집 수(K) : 4")

st.sidebar.success("실루엣 점수 : 0.7159")

st.sidebar.write("""
실루엣 점수가 0.7 이상이므로

군집 간 구분이 매우 명확한

우수한 군집화 결과이다.
""")

# ----------------------------------------------------
# 입력
# ----------------------------------------------------

st.subheader("📥 전력 사용 정보 입력")

power = st.number_input(
    "전체전력사용량",
    min_value=0.0,
    value=1.0,
    step=0.1
)

current = st.number_input(
    "전류",
    min_value=0.0,
    value=1.0,
    step=0.1
)

kitchen = st.number_input(
    "주방전력",
    min_value=0.0,
    value=0.0,
    step=0.1
)

laundry = st.number_input(
    "세탁실전력",
    min_value=0.0,
    value=0.0,
    step=0.1
)

hvac = st.number_input(
    "냉난방전력",
    min_value=0.0,
    value=0.0,
    step=0.1
)

# ----------------------------------------------------
# 군집 이름
# ----------------------------------------------------

cluster_dict = {

    0: "저전력 사용형 가정",

    1: "냉난방 집중형 가정",

    2: "주방기기 집중형 가정",

    3: "세탁실 집중형 가정"
}

# ----------------------------------------------------
# 군집 아이콘
# ----------------------------------------------------

icon_dict = {

    0: "🌱",

    1: "❄️",

    2: "🍳",

    3: "🧺"

}

# ----------------------------------------------------
# 군집 특징
# ----------------------------------------------------

feature_dict = {

0:
"""
### 🌱 특징

✅ 전체 전력 사용량이 낮음

✅ 전류 사용량이 적음

✅ 주방, 세탁실, 냉난방 기기 사용이 적음

✅ 에너지 절약형 가정
""",

1:
"""
### ❄️ 특징

✅ 냉난방 전력 사용량이 높음

✅ 에어컨 및 온수기 사용 비중이 큼

✅ 계절에 따른 전력 소비 변화가 큼

✅ 여름·겨울철 전력 소비 증가
""",

2:
"""
### 🍳 특징

✅ 주방 전력 사용량이 매우 높음

✅ 전자레인지, 전기오븐 사용 빈도가 높음

✅ 조리 활동이 많은 가정

✅ 주방기기 중심 소비 패턴
""",

3:
"""
### 🧺 특징

✅ 세탁실 전력 사용량이 매우 높음

✅ 세탁기와 건조기 사용 빈도가 높음

✅ 세탁 관련 소비가 큼

✅ 세탁 중심 소비 패턴
"""
}

# ----------------------------------------------------
# 예측
# ----------------------------------------------------

if st.button("🔍 분석하기"):

    input_df = pd.DataFrame({

        '전체전력사용량':[power],

        '전류':[current],

        '주방전력':[kitchen],

        '세탁실전력':[laundry],

        '냉난방전력':[hvac]

    })

    input_scaled = scaler.transform(input_df)

    cluster = model.predict(input_scaled)[0]

    st.divider()

    st.success(
        f"{icon_dict[cluster]} 예측 결과 : {cluster_dict[cluster]}"
    )

    st.markdown(feature_dict[cluster])

    st.subheader("📋 입력한 전력 사용 정보")

    st.dataframe(
        input_df,
        use_container_width=True
    )

st.divider()

st.caption(
    "📊 Household Power Consumption Dataset | 🤖 K-Means Clustering | 💻 Streamlit"
)