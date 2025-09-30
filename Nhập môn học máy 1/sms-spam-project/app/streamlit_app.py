import sys
from pathlib import Path
import os

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import joblib
import pandas as pd
import streamlit as st
from src.preprocess import normalize_text, tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import time

ART_DIR = Path("artifacts")

@st.cache_resource
def load_artifacts():
    model = joblib.load(ART_DIR / "best_model.joblib")
    vectorizer = joblib.load(ART_DIR / "vectorizer.joblib")
    return model, vectorizer

@st.cache_data
def train_and_evaluate_models():
    """Train and evaluate all models"""
    # Load data
    df = pd.read_csv("data/train.csv")
    df["text_norm"] = df["sms"].map(normalize_text)
    
    # Split data
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text_norm"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    
    # Vectorize
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_tr_vec = vectorizer.fit_transform(X_tr)
    X_te_vec = vectorizer.transform(X_te)
    
    # Models
    models = {
        "Naive Bayes": MultinomialNB(),
        "K-NN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        # Train
        start_time = time.time()
        model.fit(X_tr_vec, y_tr)
        train_time = time.time() - start_time
        
        # Predict
        y_pred = model.predict(X_te_vec)
        
        # Calculate metrics
        accuracy = accuracy_score(y_te, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_te, y_pred, average="weighted"
        )
        
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Train Time (s)": train_time
        })
    
    return pd.DataFrame(results)

# Streamlit UI
st.set_page_config(page_title="SMS Spam Classifier Enhanced", page_icon="📩")

st.title("📩 SMS Spam Classifier Enhanced")
st.markdown("Phân loại tin nhắn spam với đánh giá chi tiết các mô hình")

# Sidebar for navigation
page = st.sidebar.selectbox("Chọn trang", ["Dự đoán", "Đánh giá mô hình", "Thống kê dữ liệu"])

# ---------------- Trang Dự đoán ----------------
if page == "Dự đoán":
    st.header("🔮 Dự đoán tin nhắn")
    st.markdown("Nhập tin nhắn và bấm Predict để xem kết quả.")
    
    text = st.text_area("Tin nhắn", height=150, placeholder="Nhập tin nhắn cần phân loại...")
    
    if st.button("Predict", type="primary"):
        if not text.strip():
            st.warning("Vui lòng nhập nội dung.")
        else:
            model, vectorizer = load_artifacts()
            
            # Show preprocessing steps
            with st.expander("🔍 Quá trình xử lý"):
                st.write("**Tin nhắn gốc:**", text)
                normalized = normalize_text(text)
                st.write("**Sau xử lý:**", normalized)
            
            # Predict
            X = vectorizer.transform([normalized])
            pred = model.predict(X)[0]
            
            if hasattr(model, "predict_proba"):
                proba = float(model.predict_proba(X).max())
                confidence = proba
            else:
                confidence = 1.0
            
            # Display result
            col1, col2 = st.columns(2)
            with col1:
                if pred == 1:
                    st.error(f"🚨 **SPAM** ({confidence:.2%})")
                else:
                    st.success(f"✅ **HAM** ({confidence:.2%})")
            
            with col2:
                st.metric("Độ tin cậy", f"{confidence:.2%}")

# ---------------- Trang Đánh giá mô hình ----------------
elif page == "Đánh giá mô hình":
    st.header("📊 Đánh giá các mô hình")
    st.markdown("So sánh hiệu suất của các thuật toán học máy")
    
    if st.button("🔄 Chạy đánh giá", type="primary"):
        with st.spinner("Đang huấn luyện và đánh giá các mô hình..."):
            results_df = train_and_evaluate_models()
        
        # Display results
        st.subheader("📈 Kết quả đánh giá")
        st.dataframe(results_df, use_container_width=True)
        
        # Find best model
        best_idx = results_df["F1-Score"].idxmax()
        best_model = results_df.loc[best_idx, "Model"]
        best_f1 = results_df.loc[best_idx, "F1-Score"]
        st.success(f"🌟 **Mô hình tốt nhất:** {best_model} (F1-Score: {best_f1:.4f})")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 So sánh Accuracy")
            st.bar_chart(results_df.set_index("Model")["Accuracy"])
        
        with col2:
            st.subheader("📊 So sánh F1-Score")
            st.bar_chart(results_df.set_index("Model")["F1-Score"])

# ---------------- Trang Thống kê dữ liệu ----------------
elif page == "Thống kê dữ liệu":
    st.header("📈 Thống kê dữ liệu")
    
    # Load and display data stats
    df = pd.read_csv("data/train.csv")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Tổng số mẫu", f"{len(df):,}")
    
    with col2:
        ham_count = (df["label"] == 0).sum()
        st.metric("Tin nhắn HAM", f"{ham_count:,}")
    
    with col3:
        spam_count = (df["label"] == 1).sum()
        st.metric("Tin nhắn SPAM", f"{spam_count:,}")
    
    # Distribution chart
    st.subheader("📊 Phân phối nhãn")
    label_counts = df["label"].value_counts()
    st.bar_chart(label_counts)
    
    # Text length analysis
    st.subheader("📏 Phân tích độ dài văn bản")
    df["text_length"] = df["sms"].str.len()
    
    col1, col2 = st.columns(2)
    with col1:
        avg_length = df["text_length"].mean()
        st.metric("Độ dài trung bình", f"{avg_length:.1f} ký tự")
    with col2:
        max_length = df["text_length"].max()
        st.metric("Độ dài tối đa", f"{max_length} ký tự")
    
    # Sample data
    st.subheader("📝 Mẫu dữ liệu")
    st.dataframe(df[["sms", "label"]].head(10), use_container_width=True)
