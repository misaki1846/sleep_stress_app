import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="ストレスレベル予測アプリ", page_icon="😴")

# 初回起動時にCSVから学習してキャッシュ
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
    return model, features, df

model, features, df = train_model()

st.title("😴 睡眠・生活習慣からストレス度を予測")
st.write("日々の睡眠や運動の習慣を入力すると、機械学習モデル（ランダムフォレスト）が**ストレスレベル（1〜10）**を予測し、**個別アドバイスと改善シミュレーション**を表示します。")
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
    st.progress(min(max(pred / 10.0, 0.0), 1.0))

    if pred <= 4.0:
        st.success("低ストレス傾向です。今の良い生活リズムをぜひキープしてください！")
    elif pred <= 6.5:
        st.info("中程度のストレス傾向です。少しの習慣見直しで、もっと楽になる可能性があります。")
    else:
        st.error("高ストレス傾向です。しっかり休息をとることを意識してみてください。")

    # --- 個別アドバイス機能 ---
    st.subheader("3. あなたへの個別アドバイス")
    advices = []
    if sleep_duration < 7.0:
        advices.append(f"**睡眠時間（現在 {sleep_duration}時間）**：少し短めです。まずは+30分〜1時間、早めに布団に入ることを目指しましょう。")
    if sleep_quality < 7:
        advices.append(f"**睡眠の質（現在 {sleep_quality}/10）**：眠りの満足度が低めです。寝る1時間前のスマホを控える、湯船に浸かるなどリラックス時間を作るのがおすすめです。")
    if activity_level < 40:
        advices.append(f"**運動時間（現在 {activity_level}分）**：運動量が少なめです。ストレッチや軽いウォーキングを1日15〜20分から取り入れてみましょう。")
    if daily_steps < 7000:
        advices.append(f"**1日の歩数（現在 {daily_steps:,}歩）**：少し運動不足の傾向です。ひと駅分歩く、階段を使うなど日常の歩数を増やすと気分転換にもなります。")

    if advices:
        for advice in advices:
            st.markdown(f"- {advice}")
    else:
        st.write("✨ 睡眠・運動ともにバランスが取れています！引き続き無理のない範囲で続けてください。")

    # --- 機械学習による改善シミュレーション (What-if 分析) ---
    st.subheader("4. もし生活習慣を変えたら？（改善シミュレーション）")
    st.caption("現在の入力から1つだけ条件を改善した場合の、モデルによる再予測結果です。")

    scenarios = {
        "現在の予測値": input_df,
        "睡眠時間を +1時間": input_df.assign(**{'Sleep Duration': min(sleep_duration + 1.0, 10.0)}),
        "睡眠の質を +2": input_df.assign(**{'Quality of Sleep': min(sleep_quality + 2, 10)}),
        "運動時間を +30分": input_df.assign(**{'Physical Activity Level': min(activity_level + 30, 120)}),
        "歩数を +2,000歩": input_df.assign(**{'Daily Steps': min(daily_steps + 2000, 15000)})
    }

    sim_results = []
    for name, df_sim in scenarios.items():
        sim_pred = model.predict(df_sim)[0]
        diff = sim_pred - pred
        sim_results.append({
            "シナリオ": name,
            "予測ストレス": round(sim_pred, 2),
            "現在との差": "基準" if name == "現在の予測値" else f"{diff:+.2f}"
        })

    sim_df = pd.DataFrame(sim_results)
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    # 一番効果が高い改善案を自動表示
    best_row = min(sim_results[1:], key=lambda x: x["予測ストレス"])
    if best_row["予測ストレス"] < pred:
        st.success(f"💡 **モデル上の最も効果的なアクション**：**「{best_row['シナリオ']}」** で、ストレスレベルが **{best_row['現在との差']}** 変化する予測です！")

st.divider()
st.caption("データ出典: Kaggle - Sleep Health and Lifestyle Dataset")
