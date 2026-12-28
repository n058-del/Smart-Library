import joblib
import pandas as pd
import streamlit as st

from library_utils import (CLF_TARGET, CONDITION_ORDER, LEVELS, MODELS_DIR, RAW_FEATURES,
                           REG_TARGET, load_data)

st.set_page_config(page_title="Smart Library", layout="wide")
st.markdown("<style>.stApp{direction:rtl;text-align:right} [data-testid=stVegaLiteChart]{direction:ltr}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    return joblib.load(MODELS_DIR / "regressor.joblib"), joblib.load(MODELS_DIR / "classifier.joblib")


@st.cache_data
def load_predictions():
    df = load_data()
    reg, clf = load_models()
    df["predicted_demand"] = reg["model"].predict(df[RAW_FEATURES]).clip(0).round().astype(int)
    df["predicted_level"] = clf["model"].predict(df[RAW_FEATURES])
    df["change"] = df["predicted_demand"] - df["previous_month_borrows"]
    return df


reg, clf = load_models()
df = load_predictions()
st.title("📚 Smart Library")
tab1, tab2, tab3 = st.tabs(["תמונת מצב", "חיזוי לספר", "המלצות למנהל"])

with tab1:
    a, b, c = st.columns(3)
    a.metric("ספרים במאגר", f"{df.book_id.nunique():,}")
    b.metric("ממוצע השאלות בחודש הקודם", f"{df.previous_month_borrows.mean():.1f}")
    c.metric("ממוצע ביקוש צפוי (מהנתונים)", f"{df[REG_TARGET].mean():.1f}")
    left, right = st.columns(2)
    left.subheader("ספרים לפי ז'אנר")
    left.bar_chart(df.genre.value_counts())
    right.subheader("ספרים לפי רמת פופולריות")
    right.bar_chart(df[CLF_TARGET].value_counts().reindex(LEVELS), sort=False)
    left.subheader("השאלות ממוצעות לפי חודש")
    left.line_chart(df.dropna(subset=["month"]).groupby("month").previous_month_borrows.mean())
    right.subheader("חודש קודם מול החודש הבא")
    right.scatter_chart(df, x="previous_month_borrows", y=REG_TARGET)
    st.info("מה עלה מחקירת הנתונים: ההשאלות בחודש הקודם קשורות מאוד לביקוש בחודש הבא "
            f"(מתאם {df.previous_month_borrows.corr(df[REG_TARGET]):.2f}). "
            "ז'אנר, שפה ומספר עמודים משפיעים מעט מאוד. אין בנתונים ספרים ברמת Top.")

with tab2:
    mode = st.radio("ספר", ["ספר קיים", "ספר חדש"], horizontal=True)
    if mode == "ספר קיים":
        book_id = st.number_input("מזהה ספר", int(df.book_id.min()), int(df.book_id.max()), 1)
        row = df[df.book_id == book_id][RAW_FEATURES]
        st.dataframe(row, hide_index=True)
    else:
        c1, c2, c3 = st.columns(3)
        row = pd.DataFrame([{
            "pages": c1.number_input("עמודים", 1, 2000, 300),
            "year_published": c1.number_input("שנת הוצאה", 1900, 2026, 2000),
            "genre": c1.selectbox("ז'אנר", sorted(df.genre.unique())),
            "language": c1.selectbox("שפה", sorted(df.language.unique())),
            "condition": c2.selectbox("מצב", CONDITION_ORDER, index=2),
            "author_popularity": c2.slider("פופולריות המחבר", 1.0, 10.0, 5.0),
            "available_copies": c2.number_input("עותקים זמינים", 1, 100, 5),
            "avg_borrow_days": c2.number_input("ימי השאלה בממוצע", 1, 90, 24),
            "previous_month_borrows": c3.number_input("השאלות בחודש הקודם", 0, 1000, 48),
            "borrows_last_3_months": c3.number_input("השאלות ב-3 חודשים (כולל הקודם)", 0, 3000, 120),
            "borrows_last_6_months": c3.number_input("השאלות ב-6 חודשים", 0, 6000, 220),
        }])
        st.caption("המודלים למדו מספרים עם 0 עד 99 השאלות בחודש. מחוץ לטווח הזה התחזית לא אמינה.")
    if st.button("חזה", type="primary"):
        demand = max(0, round(float(reg["model"].predict(row)[0])))
        level = clf["model"].predict(row)[0]
        a, b = st.columns(2)
        a.metric("השאלות צפויות בחודש הבא", demand)
        a.caption(f"מודל: {reg['name']} · טעות ממוצעת בבדיקה: {reg['test']['MAE']:.1f} השאלות")
        b.metric("רמת פופולריות חזויה", level)
        b.caption(f"מודל: {clf['name']} · F1 בבדיקה: {clf['test']['F1 (Macro)']:.3f}")

with tab3:
    st.warning(f"התחזיות הן כלי עזר בלבד. הטעות הממוצעת היא כ-{reg['test']['MAE']:.0f} השאלות, "
               "והמודל לא מדויק יותר מהנחה שהביקוש יישאר כמו בחודש הקודם.")
    cols = ["book_id", "genre", "language", "available_copies", "previous_month_borrows", "predicted_demand"]
    n = st.slider("כמה ספרים להציג", 5, 50, 10)
    st.subheader("צפויים להיות מבוקשים במיוחד")
    st.dataframe(df.nlargest(n, "predicted_demand")[cols], hide_index=True)
    st.subheader("כדאי לשקול להגדיל מלאי")
    st.caption("הכי הרבה השאלות צפויות לכל עותק זמין")
    stock = df.assign(per_copy=(df.predicted_demand / df.available_copies).round(1))
    st.dataframe(stock.nlargest(n, "per_copy")[cols + ["per_copy"]], hide_index=True)
    st.subheader("צפויה ירידה בביקוש")
    st.caption("ההפרש הגדול ביותר בין החודש הקודם לתחזית")
    st.dataframe(df[df.change < 0].nsmallest(n, "change")[cols + ["change"]], hide_index=True)
    st.subheader("ביקוש חזוי ממוצע לפי ז'אנר")
    st.bar_chart(df.groupby("genre").predicted_demand.mean().sort_values(ascending=False), sort=False)
