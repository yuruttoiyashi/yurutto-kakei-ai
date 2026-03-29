import calendar
import os
import sqlite3
from datetime import date, datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 初期設定
# =========================
load_dotenv()

APP_TITLE = "ゆるっと家計AI"
DB_NAME = "kakeibo.db"
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

EXPENSE_CATEGORIES = [
    "食費","日用品","衣服","美容","交際費",
    "医療費","教育費","光熱費","交通費","通信費","住居費","その他"
]

INCOME_CATEGORIES = [
    "給料","副業","おこづかい","賞与","その他"
]

# =========================
# DB
# =========================
def get_conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def init_db():
    conn = get_conn()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        type TEXT,
        amount INTEGER,
        category TEXT,
        memo TEXT
    )
    """)
    conn.commit()
    conn.close()

def insert_data(d, t, amount, cat, memo):
    conn = get_conn()
    conn.execute(
        "INSERT INTO transactions (date,type,amount,category,memo) VALUES (?,?,?,?,?)",
        (d, t, amount, cat, memo)
    )
    conn.commit()
    conn.close()

def load_month(y, m):
    conn = get_conn()
    start = f"{y}-{m:02d}-01"
    end = f"{y}-{m:02d}-31"
    df = pd.read_sql(
        "SELECT * FROM transactions WHERE date BETWEEN ? AND ?",
        conn, params=(start, end)
    )
    conn.close()
    return df

# =========================
# AIアドバイス
# =========================
def ai_advice(df):
    if df.empty:
        return "まだデータが少ないよ。少しずつで大丈夫✨"

    income = df[df["type"]=="income"]["amount"].sum()
    expense = df[df["type"]=="expense"]["amount"].sum()

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    prompt = f"""
あなたはやさしい家計アドバイザーです。
ユーザーを絶対に否定しないでください。

収入: {income}
支出: {expense}

150文字以内で、やさしくアドバイスしてください。
"""

    res = client.responses.create(model=MODEL, input=prompt)
    return res.output_text

# =========================
# UI
# =========================
init_db()

st.title("🌷 ゆるっと家計AI")

tab1, tab2 = st.tabs(["入力","レポート"])

# =========================
# 入力
# =========================
with tab1:
    st.subheader("今日の記録")

    d = st.date_input("日付", value=date.today())
    memo = st.text_input("メモ")

    st.write("金額（ワンタップ）")

    col = st.columns(4)
    if col[0].button("1000"):
        st.session_state.amount = 1000
    if col[1].button("2000"):
        st.session_state.amount = 2000
    if col[2].button("3000"):
        st.session_state.amount = 3000
    if col[3].button("5000"):
        st.session_state.amount = 5000

    amount = st.number_input("金額", value=st.session_state.get("amount",0))

    t = st.radio("種別", ["支出","収入"])

    if t == "支出":
        cat = st.radio("カテゴリ", EXPENSE_CATEGORIES)
    else:
        cat = st.radio("カテゴリ", INCOME_CATEGORIES)

    if st.button("保存"):
        if amount > 0:
            insert_data(str(d), "expense" if t=="支出" else "income", amount, cat, memo)
            st.success("保存できたよ✨")
        else:
            st.warning("金額を入れてね")

# =========================
# レポート
# =========================
with tab2:
    today = date.today()
    y = st.number_input("年", value=today.year)
    m = st.number_input("月", value=today.month)

    df = load_month(int(y), int(m))

    if df.empty:
        st.info("データがないよ")
    else:
        income = df[df["type"]=="income"]["amount"].sum()
        expense = df[df["type"]=="expense"]["amount"].sum()

        col1,col2,col3 = st.columns(3)
        col1.metric("収入", income)
        col2.metric("支出", expense)
        col3.metric("収支", income-expense)

        st.subheader("📊 収支比較グラフ")

        chart_df = pd.DataFrame({
            "収入":[income],
            "支出":[expense]
        })

        st.bar_chart(chart_df)

        st.subheader("🌷 AIアドバイス")
        if st.button("アドバイス生成"):
            st.write(ai_advice(df))
