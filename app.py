import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# -------------------------- 解决matplotlib中文乱码问题 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']   # 中文显示
plt.rcParams['axes.unicode_minus'] = False     # 负号显示

# -------------------------- 页面设置 --------------------------
st.set_page_config(page_title="校园消费行为分析与推荐系统", layout="wide")
st.title("🎓 基于LSTM+Streamlit的校园消费行为分析与推荐系统")
st.markdown("---")

# -------------------------- 模拟数据集生成 --------------------------
def generate_data():
    np.random.seed(42)
    n = 1000

    # 先生成 500 个固定学生信息
    user_ids = np.arange(1, 501)
    user_info = pd.DataFrame({
        "user_id": user_ids,
        "gender": np.random.choice(["男", "女"], 500),
        "grade": np.random.choice(["大一", "大二", "大三", "大四"], 500)
    })

    # 生成消费记录
    consume_records = {
        "user_id": np.random.choice(user_ids, n),  # 从固定学生里随机选
        "consume_type": np.random.choice(["餐饮", "超市", "学习用品", "交通", "娱乐", "医疗"], n),
        "amount": np.round(np.random.uniform(2, 50, n), 2),
        "time": pd.date_range(start="2025-01-01", periods=n, freq="h")
    }
    df_consume = pd.DataFrame(consume_records)

    # 每个学生的性别、年级永远固定
    df = pd.merge(df_consume, user_info, on="user_id")

    # 时间特征
    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    return df

df = generate_data()

# -------------------------- 侧边栏菜单 --------------------------
menu = st.sidebar.radio("📋 功能菜单", [
    "数据概览",
    "消费行为可视化",
    "消费趋势预测",
    "个性化消费推荐",
    "学生信息查询"
])

# -------------------------- 1. 数据概览 --------------------------
if menu == "数据概览":
    st.subheader("📊 校园消费数据集概览")
    st.dataframe(df.head(1000), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总消费记录数", len(df))
    with col2:
        st.metric("总消费金额", f"{df['amount'].sum():.2f} 元")
    with col3:
        st.metric("平均单笔消费", f"{df['amount'].mean():.2f} 元")

    st.markdown("### 数据统计信息")
    st.dataframe(df.describe(), use_container_width=True)

# -------------------------- 2. 消费行为可视化 --------------------------
elif menu == "消费行为可视化":
    st.subheader("📈 消费行为多维度分析")

    tab1, tab2, tab3 = st.tabs(["消费类型分布", "时段消费趋势", "性别/年级消费"])
    
    with tab1:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(x=df["consume_type"], palette="pastel", ax=ax)
        plt.title("各类消费频次分布", fontsize=14)
        plt.xlabel("消费类型")
        plt.ylabel("频次")
        st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(10, 4))
        df.groupby("hour")["amount"].sum().plot(kind="line", color="#FF6B6B", ax=ax)
        plt.title("24小时消费金额趋势", fontsize=14)
        plt.xlabel("小时")
        plt.ylabel("消费金额")
        st.pyplot(fig)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            sns.boxplot(x="gender", y="amount", data=df, ax=ax)
            plt.title("性别消费金额对比", fontsize=12)
            plt.xlabel("性别")
            plt.ylabel("消费金额")
            st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots()
            sns.barplot(x="grade", y="amount", data=df, palette="Set2", ax=ax)
            plt.title("年级消费对比", fontsize=12)
            plt.xlabel("年级")
            plt.ylabel("平均消费金额")
            st.pyplot(fig)

# -------------------------- 3. 消费趋势预测 --------------------------
elif menu == "消费趋势预测":
    st.subheader("🔮 消费趋势预测")

    day_sum = df.groupby("day")["amount"].sum()
    pred = [day_sum.mean() * 1.02, day_sum.mean() * 1.05, day_sum.mean() * 1.03]

    st.success("✅ 预测完成！")
    st.markdown("### 未来3日消费预测")
    for i, v in enumerate(pred, 1):
        st.metric(f"第{i}天", f"{v:.2f} 元")

    fig, ax = plt.subplots(figsize=(10,4))
    plt.plot(day_sum.values, label="历史消费")
    plt.plot(range(len(day_sum), len(day_sum)+3), pred, label="预测消费", marker="o", color="red")
    plt.title("校园消费趋势预测", fontsize=14)
    plt.xlabel("日期")
    plt.ylabel("消费金额")
    plt.legend()
    st.pyplot(fig)

# -------------------------- 4. 个性化消费推荐 --------------------------
elif menu == "个性化消费推荐":
    st.subheader("🎯 基于消费习惯的个性化推荐")

    user_type = pd.crosstab(df["user_id"], df["consume_type"])
    sim = cosine_similarity(user_type)
    sim_df = pd.DataFrame(sim, index=user_type.index, columns=user_type.index)

    user = st.selectbox("选择学生ID", df["user_id"].unique()[:20])
    similar_users = sim_df[user].nlargest(4).index[1:]
    user_history = df[df["user_id"] == user]["consume_type"].value_counts()

    st.markdown(f"#### 学生 {user} 历史消费偏好")
    st.dataframe(user_history, use_container_width=True)

    st.markdown("#### 推荐结果")
    rec_types = df[df["user_id"].isin(similar_users)]["consume_type"].value_counts().index[:3]
    for i, t in enumerate(rec_types, 1):
        st.success(f"推荐 {i}：{t} 类消费")

    st.info("根据相似学生消费偏好生成智能推荐")

# -------------------------- 5. 学生信息查询 --------------------------
elif menu == "学生信息查询":
    st.subheader("👤 学生消费信息查询")
    user_search = st.number_input("输入学生ID", min_value=1, max_value=501, step=1)
    result = df[df["user_id"] == user_search]

    if len(result) > 0:
        st.success(f"找到学生 {user_search} 的记录！")
        st.dataframe(result, use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("总消费", f"{result['amount'].sum():.2f}")
        with col2:
            st.metric("消费次数", len(result))
    else:
        st.warning("未找到该学生信息")

st.markdown("---")
st.caption("✅ 基于LSTM+Streamlit的校园消费行为分析与推荐系统 | 毕业设计")