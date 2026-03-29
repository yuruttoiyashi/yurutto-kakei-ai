import base64
import calendar
import json
import math
import os
import re
import sqlite3
from collections import defaultdict
from datetime import date, datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# =========================
# 初期設定
# =========================
load_dotenv()

APP_TITLE = "ゆるっと家計AI"
DB_NAME = "kakeibo.db"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
MAX_IMAGE_SIZE = (1800, 1800)

EXPENSE_CATEGORIES = [
    "食費",
    "日用品",
    "衣服",
    "美容",
    "交際費",
    "医療費",
    "教育費",
    "光熱費",
    "交通費",
    "通信費",
    "住居費",
    "その他",
]

INCOME_CATEGORIES = [
    "給料",
    "おこづかい",
    "賞与",
    "副業",
    "投資",
    "臨時収入",
    "その他",
]

CATEGORY_ICON_MAP = {
    "食費": "🍚",
    "日用品": "🧴",
    "衣服": "👕",
    "美容": "💄",
    "交際費": "🥂",
    "医療費": "💊",
    "教育費": "✏️",
    "光熱費": "💡",
    "交通費": "🚃",
    "通信費": "📱",
    "住居費": "🏠",
    "その他": "📦",
    "給料": "💼",
    "おこづかい": "🐷",
    "賞与": "🎁",
    "副業": "💻",
    "投資": "📈",
    "臨時収入": "✨",
}


# =========================
# DB
# =========================
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            txn_date TEXT NOT NULL,
            txn_type TEXT NOT NULL,
            amount INTEGER NOT NULL,
            category TEXT NOT NULL,
            memo TEXT,
            source TEXT DEFAULT 'manual',
            store_name TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_transaction(
    txn_date: str,
    txn_type: str,
    amount: int,
    category: str,
    memo: str = "",
    source: str = "manual",
    store_name: str = "",
) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO transactions (
            txn_date, txn_type, amount, category, memo, source, store_name, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            txn_date,
            txn_type,
            amount,
            category,
            memo,
            source,
            store_name,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()


def load_transactions(year: int, month: int) -> pd.DataFrame:
    start = f"{year:04d}-{month:02d}-01"
    _, last_day = calendar.monthrange(year, month)
    end = f"{year:04d}-{month:02d}-{last_day:02d}"

    conn = get_conn()
    df = pd.read_sql_query(
        """
        SELECT *
        FROM transactions
        WHERE txn_date BETWEEN ? AND ?
        ORDER BY txn_date DESC, id DESC
        """,
        conn,
        params=(start, end),
    )
    conn.close()
    return df


def load_recent_transactions(limit: int = 20) -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql_query(
        """
        SELECT *
        FROM transactions
        ORDER BY txn_date DESC, id DESC
        LIMIT ?
        """,
        conn,
        params=(limit,),
    )
    conn.close()
    return df


def delete_transaction(txn_id: int) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM transactions WHERE id = ?", (txn_id,))
    conn.commit()
    conn.close()


# =========================
# 共通
# =========================
def get_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY が見つかりません。.env に設定してください。")
    return api_key


def get_client() -> OpenAI:
    return OpenAI(api_key=get_api_key())


def safe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)

    text = str(value)
    text = text.replace("¥", "").replace("円", "").replace(",", "").strip()
    m = re.search(r"-?\d+", text)
    if not m:
        return None
    return int(m.group(0))


def normalize_date(date_str: Optional[str]) -> str:
    if not date_str:
        return date.today().isoformat()

    candidates = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%Y年%m月%d日",
        "%m/%d/%Y",
        "%d/%m/%Y",
    ]

    cleaned = str(date_str).strip()
    for fmt in candidates:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    cleaned = (
        cleaned.replace("年", "/")
        .replace("月", "/")
        .replace("日", "")
        .replace(".", "/")
        .replace("-", "/")
    )

    try:
        return datetime.strptime(cleaned, "%Y/%m/%d").strftime("%Y-%m-%d")
    except ValueError:
        return date.today().isoformat()


def optimize_image(uploaded_file) -> str:
    image = Image.open(uploaded_file).convert("RGB")
    image.thumbnail(MAX_IMAGE_SIZE)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    image_bytes = buffer.getvalue()

    mime_type = "image/jpeg"
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{image_b64}"


def extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError("JSON を取り出せませんでした。")


def normalize_expense_category(category: Optional[str]) -> str:
    if not category:
        return "その他"

    category = str(category).strip()

    if category in EXPENSE_CATEGORIES:
        return category

    mapping = {
        "食品": "食費",
        "飲食": "食費",
        "スーパー": "食費",
        "コンビニ": "食費",
        "ドラッグストア": "日用品",
        "生活用品": "日用品",
        "服": "衣服",
        "ファッション": "衣服",
        "コスメ": "美容",
        "化粧品": "美容",
        "病院": "医療費",
        "薬": "医療費",
        "電気": "光熱費",
        "ガス": "光熱費",
        "水道": "光熱費",
        "電車": "交通費",
        "バス": "交通費",
        "タクシー": "交通費",
        "スマホ": "通信費",
        "携帯": "通信費",
        "家賃": "住居費",
    }

    for key, value in mapping.items():
        if key in category:
            return value

    return "その他"


def apply_theme(theme_name: str) -> None:
    theme_map = {
        "やさしいピンク": {
            "bg1": "#fff7fb",
            "bg2": "#fff0f6",
            "card": "#ffffff",
            "text": "#3d2942",
            "muted": "#7b647e",
            "accent": "#e97db4",
            "border": "#f2cde0",
            "selected_bg": "#ffe2f0",
        },
        "クールブルー": {
            "bg1": "#f6fbff",
            "bg2": "#eef7ff",
            "card": "#ffffff",
            "text": "#223244",
            "muted": "#607489",
            "accent": "#5aa6ff",
            "border": "#d5e6f7",
            "selected_bg": "#ddeeff",
        },
        "モノトーンブラック": {
            "bg1": "#171717",
            "bg2": "#222222",
            "card": "#2a2a2a",
            "text": "#f4f4f4",
            "muted": "#bdbdbd",
            "accent": "#7cc6ff",
            "border": "#404040",
            "selected_bg": "#353535",
        },
    }

    theme = theme_map.get(theme_name, theme_map["やさしいピンク"])
    st.session_state["_theme"] = theme

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(180deg, {theme["bg1"]} 0%, {theme["bg2"]} 100%);
            color: {theme["text"]};
        }}

        div[data-testid="stMetric"] {{
            background: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 18px;
            padding: 12px;
        }}

        div.stButton > button {{
            border-radius: 999px;
            border: none;
            background: {theme["accent"]};
            color: white;
            font-weight: 700;
            padding: 0.6rem 1rem;
        }}

        div[data-testid="stForm"] {{
            background: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 20px;
            padding: 1rem;
        }}

        .soft-card {{
            background: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 20px;
            padding: 16px;
            margin-bottom: 12px;
            color: {theme["text"]};
        }}

        .soft-note {{
            font-size: 0.95rem;
            color: {theme["muted"]};
        }}

        .category-label {{
            font-size: 0.9rem;
            color: {theme["muted"]};
            margin-top: 0.4rem;
        }}

        .selected-category-box {{
            background: {theme["selected_bg"]};
            border: 1px solid {theme["border"]};
            border-radius: 16px;
            padding: 12px;
            margin: 8px 0 14px 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================
# カテゴリボタンUI
# =========================
def render_category_buttons(
    categories: List[str],
    session_key: str,
    title: str = "カテゴリ",
    columns_count: int = 4,
) -> str:
    if session_key not in st.session_state or st.session_state[session_key] not in categories:
        st.session_state[session_key] = categories[0]

    selected = st.session_state[session_key]

    st.markdown(f"**{title}**")
    rows = math.ceil(len(categories) / columns_count)

    for row in range(rows):
        cols = st.columns(columns_count)
        start = row * columns_count
        end = start + columns_count
        row_categories = categories[start:end]

        for i, cat in enumerate(row_categories):
            icon = CATEGORY_ICON_MAP.get(cat, "📌")
            label = f"{icon} {cat}"
            button_type = "primary" if selected == cat else "secondary"
            if cols[i].button(label, key=f"{session_key}_{cat}", use_container_width=True, type=button_type):
                st.session_state[session_key] = cat
                st.rerun()

    st.markdown(
        f"""
        <div class="selected-category-box">
            <div class="category-label">選択中のカテゴリ</div>
            <div style="font-size:1.1rem; font-weight:700;">{CATEGORY_ICON_MAP.get(st.session_state[session_key], "📌")} {st.session_state[session_key]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return st.session_state[session_key]


# =========================
# AI: レシート解析
# =========================
def normalize_total_candidates(value: Any) -> List[int]:
    if value is None:
        return []

    results: List[int] = []

    if isinstance(value, list):
        for item in value:
            n = safe_int(item)
            if n is not None and n >= 0:
                results.append(n)
    else:
        n = safe_int(value)
        if n is not None and n >= 0:
            results.append(n)

    unique_results = []
    seen = set()
    for n in results:
        if n not in seen:
            unique_results.append(n)
            seen.add(n)

    return unique_results


def choose_best_amount(total_amount: Optional[int], total_candidates: List[int]) -> Optional[int]:
    candidates = []

    if total_amount is not None and total_amount >= 0:
        candidates.append(total_amount)

    for c in total_candidates:
        if c not in candidates:
            candidates.append(c)

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    return max(candidates)


def is_amount_suspicious(selected_amount: Optional[int], total_candidates: List[int]) -> bool:
    if selected_amount is None:
        return True

    if len(total_candidates) >= 2:
        min_val = min(total_candidates)
        max_val = max(total_candidates)
        if min_val > 0 and max_val / max(min_val, 1) >= 5:
            return True

    return False


def analyze_receipt_with_openai(data_url: str, model: str) -> Dict[str, Any]:
    client = get_client()

    prompt = f"""
あなたは日本の家計簿アプリ向けのレシート分類アシスタントです。
この画像はレシートです。

以下の情報だけを抽出してください。
必ず JSON オブジェクトのみを返してください。
説明文、前置き、コードブロックは不要です。

出力形式:
{{
  "store_name": "店舗名",
  "date": "YYYY-MM-DD または原文",
  "total_amount": 1234,
  "total_candidates": [1234, 1334],
  "category": "カテゴリ",
  "confidence": 0.0,
  "memo": "短いメモ"
}}

カテゴリは必ず次の中から1つだけ選んでください:
{json.dumps(EXPENSE_CATEGORIES, ensure_ascii=False)}

ルール:
- 商品名は不要です。絶対に出力しないでください
- 明細は不要です
- 店名やレシート全体からカテゴリを推定してよいです
- 分からない場合は「その他」を選んでください
- total_amount はレシートの「合計」「合計金額」「お支払金額」「TOTAL」などを最優先で読んでください
- 個別商品の金額は total_amount に使わないでください
- total_candidates には、合計として読める候補を最大3つまで入れてください
- 先頭の数字が欠けている可能性にも注意してください
- 小さすぎる金額が見えた場合、より大きい合計候補がないか再確認してください
- confidence は 0.0〜1.0 の数値です
- memo は 20文字前後の短い説明です
"""

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": data_url,
                        "detail": "high",
                    },
                ],
            }
        ],
    )

    parsed = extract_json_block(response.output_text)

    ai_total_amount = safe_int(parsed.get("total_amount"))
    total_candidates = normalize_total_candidates(parsed.get("total_candidates"))
    best_amount = choose_best_amount(ai_total_amount, total_candidates)

    if best_amount is not None and best_amount not in total_candidates:
        total_candidates = [best_amount] + total_candidates

    return {
        "store_name": parsed.get("store_name"),
        "date": normalize_date(parsed.get("date")),
        "total_amount": best_amount,
        "total_candidates": total_candidates,
        "category": normalize_expense_category(parsed.get("category")),
        "confidence": parsed.get("confidence"),
        "memo": parsed.get("memo"),
        "amount_warning": is_amount_suspicious(best_amount, total_candidates),
    }


# =========================
# AI: 寄り添いアドバイス
# =========================
def build_month_summary(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {
            "income_total": 0,
            "expense_total": 0,
            "balance": 0,
            "expense_by_category": {},
            "income_count": 0,
            "expense_count": 0,
        }

    income_df = df[df["txn_type"] == "income"]
    expense_df = df[df["txn_type"] == "expense"]

    expense_by_category = (
        expense_df.groupby("category")["amount"].sum().sort_values(ascending=False).to_dict()
        if not expense_df.empty
        else {}
    )

    income_total = int(income_df["amount"].sum()) if not income_df.empty else 0
    expense_total = int(expense_df["amount"].sum()) if not expense_df.empty else 0

    return {
        "income_total": income_total,
        "expense_total": expense_total,
        "balance": income_total - expense_total,
        "expense_by_category": expense_by_category,
        "income_count": len(income_df),
        "expense_count": len(expense_df),
    }


def generate_supportive_advice(model: str, year: int, month: int, monthly_df: pd.DataFrame) -> str:
    client = get_client()
    summary = build_month_summary(monthly_df)
    recent = monthly_df[["txn_date", "txn_type", "category", "amount", "memo"]].head(12).to_dict("records")

    prompt = f"""
あなたは、発達障害のある人でも安心して使える家計簿アプリのやさしいアドバイザーです。
ユーザーを責めないでください。
不安をあおらないでください。
命令口調は使わないでください。
数字の改善点は伝えてよいですが、必ず寄り添う言い方にしてください。

対象月: {year}年{month}月

月次サマリー:
{json.dumps(summary, ensure_ascii=False)}

最近の記録:
{json.dumps(recent, ensure_ascii=False)}

出力ルール:
- 150〜220文字くらい
- 日本語
- やさしい口調
- まず「できていること」を褒める
- 次に「無理のない見直しポイント」を1〜2個だけ伝える
- 最後に安心できる一言で締める
- 箇条書きではなく自然な文章で返す
"""

    response = client.responses.create(model=model, input=prompt)
    return response.output_text.strip()


# =========================
# 集計
# =========================
def make_daily_calendar_df(df: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    by_day = defaultdict(lambda: {"income": 0, "expense": 0})

    if not df.empty:
        for _, row in df.iterrows():
            d = int(str(row["txn_date"]).split("-")[-1])
            if row["txn_type"] == "income":
                by_day[d]["income"] += int(row["amount"])
            else:
                by_day[d]["expense"] += int(row["amount"])

    weeks = calendar.monthcalendar(year, month)
    rows = []
    for week in weeks:
        row = []
        for d in week:
            if d == 0:
                row.append("")
            else:
                income = by_day[d]["income"]
                expense = by_day[d]["expense"]
                balance = income - expense
                row.append(f"{d}\n収:{income:,}\n支:{expense:,}\n差:{balance:,}")
        rows.append(row)

    return pd.DataFrame(rows, columns=["月", "火", "水", "木", "金", "土", "日"])


def make_category_df(df: pd.DataFrame, txn_type: str) -> pd.DataFrame:
    filtered = df[df["txn_type"] == txn_type].copy()
    if filtered.empty:
        return pd.DataFrame(columns=["category", "amount"])

    return (
        filtered.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )


# =========================
# UI部品
# =========================
def render_header_card(title: str, description: str, emoji: str = "🌷") -> None:
    st.markdown(
        f"""
        <div class="soft-card">
            <div style="font-size:1.8rem;">{emoji}</div>
            <h3 style="margin-bottom:0.3rem;">{title}</h3>
            <div class="soft-note">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# アプリ
# =========================
init_db()

st.set_page_config(page_title=APP_TITLE, page_icon="🧾", layout="wide")

if "theme_name" not in st.session_state:
    st.session_state.theme_name = "やさしいピンク"

today = date.today()
current_year = today.year
current_month = today.month

apply_theme(st.session_state.theme_name)

st.title("🧾 ゆるっと家計AI")
st.caption("手入力も、レシート読み取りも。やさしく続けるための家計簿。")

with st.sidebar:
    st.header("⚙ 設定")
    st.session_state.theme_name = st.selectbox(
        "テーマカラー",
        ["やさしいピンク", "クールブルー", "モノトーンブラック"],
        index=["やさしいピンク", "クールブルー", "モノトーンブラック"].index(st.session_state.theme_name),
    )
    model_name = st.text_input("AIモデル名", value=DEFAULT_MODEL)
    selected_year = st.number_input("年", min_value=2020, max_value=2100, value=current_year, step=1)
    selected_month = st.number_input("月", min_value=1, max_value=12, value=current_month, step=1)
    apply_theme(st.session_state.theme_name)

tab_input, tab_calendar, tab_report, tab_other = st.tabs(["✍ 入力", "🗓 カレンダー", "📊 レポート", "⋯ その他"])

with tab_input:
    render_header_card("入力", "今日は手入力でも、レシート読み取りでも大丈夫。やりやすい方で進めてね。", "✨")

    sub_manual_expense, sub_manual_income, sub_receipt = st.tabs(["支出入力", "収入入力", "レシートAI"])

    with sub_manual_expense:
        st.subheader("支出を入力する")
        exp_date = st.date_input("日付", value=today, key="exp_date")
        exp_memo = st.text_input("メモ", placeholder="例：スーパー、コンビニ、お昼", key="exp_memo")
        exp_amount = st.number_input("支出", min_value=0, step=1, value=0, key="exp_amount")
        exp_category = render_category_buttons(EXPENSE_CATEGORIES, "expense_category_btn", "カテゴリ", 4)

        if st.button("支出を保存する", key="save_expense"):
            if exp_amount <= 0:
                st.warning("金額を入れてね。")
            else:
                insert_transaction(
                    txn_date=exp_date.strftime("%Y-%m-%d"),
                    txn_type="expense",
                    amount=int(exp_amount),
                    category=exp_category,
                    memo=exp_memo,
                    source="manual",
                    store_name="",
                )
                st.success("支出を保存したよ。えらい✨")

    with sub_manual_income:
        st.subheader("収入を入力する")
        inc_date = st.date_input("日付 ", value=today, key="inc_date")
        inc_memo = st.text_input("メモ ", placeholder="例：給料、副業、臨時収入", key="inc_memo")
        inc_amount = st.number_input("収入", min_value=0, step=1, value=0, key="inc_amount")
        inc_category = render_category_buttons(INCOME_CATEGORIES, "income_category_btn", "カテゴリ", 4)

        if st.button("収入を保存する", key="save_income"):
            if inc_amount <= 0:
                st.warning("金額を入れてね。")
            else:
                insert_transaction(
                    txn_date=inc_date.strftime("%Y-%m-%d"),
                    txn_type="income",
                    amount=int(inc_amount),
                    category=inc_category,
                    memo=inc_memo,
                    source="manual",
                    store_name="",
                )
                st.success("収入を保存したよ。よくできた✨")

    with sub_receipt:
        st.subheader("レシートを読み取る")
        st.caption("カテゴリと合計金額をやさしく判定するよ。最後に確認してから保存できるよ。")

        uploaded_file = st.file_uploader(
            "レシート画像を選んでください",
            type=["png", "jpg", "jpeg", "webp"],
            key="receipt_uploader",
        )

        if uploaded_file is not None:
            st.image(uploaded_file, caption="アップロード画像", use_container_width=True)

            if st.button("AIで読み取る", type="primary", key="run_receipt_ai"):
                try:
                    with st.spinner("レシートを読み取り中です…"):
                        data_url = optimize_image(uploaded_file)
                        receipt_result = analyze_receipt_with_openai(data_url, model_name)
                    st.session_state["receipt_result"] = receipt_result
                    st.session_state["receipt_category_btn"] = receipt_result["category"]
                    st.success("読み取れたよ。内容を確認してね。")
                except Exception as e:
                    st.error(f"読み取りに失敗しました: {e}")

        receipt_result = st.session_state.get("receipt_result")
        if receipt_result:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("店舗名", receipt_result["store_name"] or "不明")
                st.metric("日付", receipt_result["date"] or "不明")
            with col2:
                amount_text = (
                    f"{receipt_result['total_amount']:,} 円"
                    if receipt_result["total_amount"] is not None
                    else "不明"
                )
                st.metric("合計金額", amount_text)
                st.metric("カテゴリ", receipt_result["category"])

            if receipt_result.get("amount_warning"):
                st.warning("合計金額が少し怪しいかもしれないので、保存前に確認してね。")

            candidates = receipt_result.get("total_candidates", [])
            if candidates:
                st.write("**金額候補:** " + " / ".join([f"{x:,}円" for x in candidates]))

            fixed_date = st.date_input(
                "保存する日付",
                value=datetime.strptime(receipt_result["date"], "%Y-%m-%d").date()
                if receipt_result.get("date")
                else today,
                key="receipt_fixed_date",
            )
            fixed_store = st.text_input("店舗名", value=receipt_result.get("store_name") or "", key="receipt_store")
            fixed_amount = st.number_input(
                "合計金額",
                min_value=0,
                step=1,
                value=int(receipt_result["total_amount"] or 0),
                key="receipt_amount",
            )
            fixed_memo = st.text_input("メモ", value=receipt_result.get("memo") or "", key="receipt_memo")
            fixed_category = render_category_buttons(EXPENSE_CATEGORIES, "receipt_category_btn", "カテゴリ", 4)

            if st.button("この内容で保存する", key="save_receipt"):
                if fixed_amount <= 0:
                    st.warning("金額を確認してね。")
                else:
                    insert_transaction(
                        txn_date=fixed_date.strftime("%Y-%m-%d"),
                        txn_type="expense",
                        amount=int(fixed_amount),
                        category=fixed_category,
                        memo=fixed_memo,
                        source="receipt_ai",
                        store_name=fixed_store,
                    )
                    st.success("レシート内容を保存したよ。いい感じ✨")
                    st.session_state["receipt_result"] = None

    st.markdown("---")
    st.subheader("最近の記録")
    recent_df = load_recent_transactions(limit=12)
    if recent_df.empty:
        st.info("まだ記録がないよ。最初の1件を入れてみよう。")
    else:
        display_df = recent_df.rename(
            columns={
                "txn_date": "日付",
                "txn_type": "種別",
                "amount": "金額",
                "category": "カテゴリ",
                "memo": "メモ",
                "store_name": "店舗名",
                "source": "入力方法",
            }
        )
        st.dataframe(
            display_df[["日付", "種別", "金額", "カテゴリ", "店舗名", "メモ", "入力方法"]],
            use_container_width=True,
            hide_index=True,
        )

with tab_calendar:
    render_header_card("カレンダー", "1日ごとの収入・支出が見えるよ。空白の日があっても大丈夫。", "🗓")
    month_df = load_transactions(int(selected_year), int(selected_month))
    cal_df = make_daily_calendar_df(month_df, int(selected_year), int(selected_month))
    summary = build_month_summary(month_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("収入", f"{summary['income_total']:,} 円")
    col2.metric("支出", f"{summary['expense_total']:,} 円")
    col3.metric("収支", f"{summary['balance']:,} 円")

    st.subheader(f"{int(selected_year)}年{int(selected_month)}月")
    st.dataframe(cal_df, use_container_width=True, hide_index=True)

with tab_report:
    render_header_card("レポート", "今月の流れを見ながら、必要ならやさしいアドバイスも受け取れるよ。", "📊")
    month_df = load_transactions(int(selected_year), int(selected_month))
    summary = build_month_summary(month_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("支出", f"{summary['expense_total']:,} 円")
    col2.metric("収入", f"{summary['income_total']:,} 円")
    col3.metric("収支", f"{summary['balance']:,} 円")

    expense_cat_df = make_category_df(month_df, "expense")
    income_cat_df = make_category_df(month_df, "income")

    exp_tab, inc_tab, advice_tab = st.tabs(["支出", "収入", "AI寄り添いアドバイス"])

    with exp_tab:
        if expense_cat_df.empty:
            st.info("今月の支出データはまだないよ。")
        else:
            st.dataframe(expense_cat_df.rename(columns={"category": "カテゴリ", "amount": "金額"}), use_container_width=True, hide_index=True)
            st.bar_chart(expense_cat_df.set_index("category")["amount"])

    with inc_tab:
        if income_cat_df.empty:
            st.info("今月の収入データはまだないよ。")
        else:
            st.dataframe(income_cat_df.rename(columns={"category": "カテゴリ", "amount": "金額"}), use_container_width=True, hide_index=True)
            st.bar_chart(income_cat_df.set_index("category")["amount"])

    with advice_tab:
        st.write("家計の状態を見て、やさしい言葉でひとことアドバイスを出すよ。")
        if st.button("AIアドバイスを作る", key="gen_advice"):
            try:
                if month_df.empty:
                    st.info("まだ今月の記録が少ないから、1件以上入れてから試してみてね。")
                else:
                    with st.spinner("やさしいアドバイスを考えています…"):
                        advice_text = generate_supportive_advice(
                            model=model_name,
                            year=int(selected_year),
                            month=int(selected_month),
                            monthly_df=month_df,
                        )
                    st.markdown(
                        f"""
                        <div class="soft-card">
                            <h4>🌷 今月のやさしいアドバイス</h4>
                            <p style="line-height:1.9;">{advice_text}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                st.error(f"アドバイス生成に失敗しました: {e}")

with tab_other:
    render_header_card("その他", "設定やデータ確認の場所だよ。少しずつ整えていけば大丈夫。", "⚙")
    all_df = load_recent_transactions(limit=1000)

    if all_df.empty:
        st.info("まだデータは入っていないよ。")
    else:
        st.dataframe(all_df, use_container_width=True, hide_index=True)

        csv_data = all_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "CSVでダウンロード",
            data=csv_data,
            file_name="yurutto_kakei_data.csv",
            mime="text/csv",
        )

        delete_options = {
            f"{row['id']} | {row['txn_date']} | {row['txn_type']} | {row['category']} | {row['amount']:,}円": row["id"]
            for _, row in all_df.iterrows()
        }
        selected_delete_label = st.selectbox("削除する記録を選ぶ", list(delete_options.keys()))
        if st.button("選んだ記録を削除する", key="delete_txn"):
            delete_transaction(delete_options[selected_delete_label])
            st.success("削除したよ。")
            st.rerun()
            