import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="ストレスレベル予測アプリ", page_icon="😴")

# 初回起動時にCSVから学習してキャッシュ（バージョン違いエラー防止）
@st.cache_resource
def train_model():
    df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')
    features = [
        'Age',
        'Sleep Duration',
        'Quality of Sleep',
        'Physical Activity Level',
        'Daily Steps'
    ]
    X = df[features]
    y = df['Stress Level']

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, features

model, features = train_model()

st.title("😴 睡眠・生活習慣からストレス度を予測")
st.write("日々の睡眠や運動の習慣を入力すると、機械学習モデル（ランダムフォレスト）が**ストレスレベル（1〜10）**を予測します。")
st.warning("⚠️ **注意**：本アプリは公開データセットをもとにした学習・デモ用です。医学的な診断を行うものではありません。")

st.divider()
st.subheader("1. あなたの生活習慣を入力してください")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("年齢", min_value=18, max_value=70, value=28)
    sleep_duration = st.slider("1日の睡眠時間（時間）", min_value=4.0, max_value=10.0, value=6.5, step=0.1)
    sleep_quality = st.slider("睡眠の質（1: 悪い 〜 10: とても良い）", min_value=1, max_value=10, value=7)

with col2:
    activity_level = st.slider("1日の運動時間（分）", min_value=0, max_value=120, value=45, step=5)
    daily_steps = st.slider("1日の歩数", min_value=1000, max_value=15000, value=6000, step=500)

if st.button("ストレス度を予測する！", type="primary", use_container_width=True):
    input_df = pd.DataFrame({
        'Age': [age],
        'Sleep Duration': [sleep_duration],
        'Quality of Sleep': [sleep_quality],
        'Physical Activity Level': [activity_level],
        'Daily Steps': [daily_steps]
    })

    pred = model.predict(input_df)[0]

    st.divider()
    st.subheader("2. 予測結果")
    st.metric(label="予測ストレスレベル（10段階）", value=f"{pred:.1f} / 10")

    # ストレス度合いに応じてメッセージとプログレスバーを表示
    st.progress(min(max(pred / 10.0, 0.0), 1.0))

    if pred <= 4.0:
        st.success("低ストレス傾向です。良い生活リズムが保てていそうです！")
    elif pred <= 6.5:
        st.info("中程度のストレス傾向です。睡眠時間を少し延ばすと改善するかもしれません。")
    else:
        st.error("高ストレス傾向です。しっかり休息をとることを意識してみてください。")

st.divider()
st.caption("データ出典: Kaggle - Sleep Health and Lifestyle Dataset")
