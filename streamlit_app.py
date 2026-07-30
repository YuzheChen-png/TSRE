import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tsre_score(text: str) -> float:
    variants = [
        text,
        text[::-1],
        text[:len(text)//2] + text[len(text)//2:][::-1],
        ' '.join(text.split()[::-1]) if len(text.split())>1 else text + ' random',
        text + ' ' + text[::-1],
    ]
    vectorizer = TfidfVectorizer(ngram_range=(1,3), max_features=200, analyzer='char_wb')
    try:
        vectors = vectorizer.fit_transform(variants).toarray()
    except:
        return 0.0
    sims = [cosine_similarity([vectors[0]], [vectors[i]])[0][0] for i in range(1, len(vectors))]
    if len(sims) >= 4:
        return float(np.average(sims, weights=[1.0, 0.8, 0.6, 0.4]))
    return float(np.mean(sims)) if sims else 0.0

st.set_page_config(page_title="TSRE 自指检测", page_icon="🔍")
st.title("🔍 天龙·自指检测器 (TSRE)")
st.markdown("粘贴一段文本，检测其逻辑自洽程度")

text_input = st.text_area("请输入要检测的文本", height=200)

if st.button("开始检测"):
    if not text_input.strip():
        st.warning("请先输入文本")
    else:
        with st.spinner("分析中..."):
            score = tsre_score(text_input)
            score_percent = score * 100
            if score >= 0.7:
                level = "高自指性（逻辑自洽，结构闭环）"
                color = "green"
            elif score >= 0.5:
                level = "中自指性（部分自洽，存在冗余）"
                color = "orange"
            else:
                level = "低自指性（结构松散，需整合）"
                color = "red"
            st.markdown(f"### 自指分数：**{score:.4f}** ({score_percent:.1f}%)")
            st.markdown(f"<span style='color:{color}; font-weight:bold;'>判定：{level}</span>", unsafe_allow_html=True)
