# app.py
import streamlit as st
import pickle
import pandas as pd
import numpy as np

# モデルと前処理を読み込む
with open("model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
label_encoders = model_data["label_encoders"]
X_train = model_data["X_train"]  # 欠損補完用の中央値

# 安全変換関数
def safe_transform(le, values):
    safe_values = []
    for v in values:
        if v in le.classes_:
            safe_values.append(v)
        else:
            safe_values.append('NaNカテゴリ')
    return le.transform(safe_values)

# 前処理
def preprocess_input(df_input):
    df_proc = df_input.copy()
    for col in df_proc.columns:
        if col in label_encoders:
            df_proc[col] = df_proc[col].fillna('NaNカテゴリ')
            df_proc[col] = safe_transform(label_encoders[col], df_proc[col])
        else:
            df_proc[col] = df_proc[col].fillna(X_train[col].median())
    return df_proc

# UI
st.title("マンション予測価格（西葛西モデル）")

面積 = st.number_input("面積（㎡）", min_value=30, max_value=150, value=75)
駅徒歩 = st.number_input("最寄駅：距離（分）", min_value=1, max_value=30, value=7)
築年 = st.number_input("建築年（西暦）", min_value=1980, max_value=2025, value=2015)

if st.button("予測する"):
    base_data = {
        '種類': '中古マンション等',
        '価格情報区分': '成約価格情報',
        '市区町村コード': 13123,
        '都道府県名': '東京都',
        '市区町村名': '江戸川区',
        '地区名': '西葛西',
        '最寄駅：名称': '西葛西',
        '最寄駅：距離（分）': 駅徒歩,
        '間取り': '３ＬＤＫ',
        '面積（㎡）': 面積,
        '建築年': f"{築年}年",
        '建物の構造': 'ＲＣ',
        '用途': np.nan,
        '今後の利用目的': np.nan,
        '都市計画': '１種住居',
        '建ぺい率（％）': np.nan,
        '容積率（％）': np.nan,
        '取引時期': '2024年第2四半期',
        '改装': np.nan,
        '取引の事情等': np.nan
    }
    df_temp = pd.DataFrame([base_data])
    pred_price = model.predict(preprocess_input(df_temp))[0]
    st.success(f"予測価格：{pred_price:,.0f} 円")
