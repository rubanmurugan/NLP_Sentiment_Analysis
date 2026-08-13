import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud
from collections import Counter

import joblib


df = pd.read_excel(
    "chatgpt_style_reviews_dataset.xlsx"
)

model = joblib.load(
    "models/sentiment_model.pkl"
)

tfidf = joblib.load(
    "models/tfidf_vectorizer.pkl"
)



st.set_page_config(
    page_title="AI Echo",
    page_icon="💬",
    layout="wide"
)

st.title(
    "💬 AI Echo: Your Smartest Conversational Partner"
)

st.write(
    "Sentiment Analysis Dashboard for ChatGPT User Reviews"
)


def rating_to_sentiment(rating):

    if rating <= 2:
        return "Negative"

    elif rating == 3:
        return "Neutral"

    else:
        return "Positive"


df["sentiment"] = df["rating"].apply(
    rating_to_sentiment
)


st.sidebar.header("Filters")

platforms = st.sidebar.multiselect(
    "Platform",
    options=df["platform"].dropna().unique(),
    default=df["platform"].dropna().unique()
)

locations = st.sidebar.multiselect(
    "Location",
    options=df["location"].dropna().unique(),
    default=df["location"].dropna().unique()
)



filtered_df = df[
    df["platform"].isin(platforms)
    &
    df["location"].isin(locations)
]



filtered_df = df[
    df["platform"].isin(platforms)
    &
    df["location"].isin(locations)
]




st.subheader("Overall Sentiment")

sentiment_counts = (
    filtered_df["sentiment"]
    .value_counts()
)

fig, ax = plt.subplots()

sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values,
    ax=ax
)

ax.set_xlabel("Sentiment")
ax.set_ylabel("Number of Reviews")

st.pyplot(fig)



st.subheader("Rating Distribution")

rating_counts = (
    filtered_df["rating"]
    .value_counts()
    .sort_index()
)

fig, ax = plt.subplots()

sns.barplot(
    x=rating_counts.index,
    y=rating_counts.values,
    ax=ax
)

ax.set_xlabel("Rating")
ax.set_ylabel("Number of Reviews")

st.pyplot(fig)



st.subheader("Platform Comparison")

platform_avg = (
    filtered_df
    .groupby("platform")["rating"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()

sns.barplot(
    data=platform_avg,
    x="platform",
    y="rating",
    ax=ax
)

ax.set_ylabel("Average Rating")

st.pyplot(fig)




st.subheader(
    "Verified vs Non-Verified Users"
)

verified_avg = (
    filtered_df
    .groupby("verified_purchase")["rating"]
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()

sns.barplot(
    data=verified_avg,
    x="verified_purchase",
    y="rating",
    ax=ax
)

ax.set_ylabel("Average Rating")

st.pyplot(fig)


filtered_df["date"] = pd.to_datetime(
    filtered_df["date"],
    errors="coerce"
)

monthly = (
    filtered_df
    .set_index("date")
    .resample("ME")["rating"]
    .mean()
    .reset_index()
)

st.subheader("Average Rating Over Time")

st.line_chart(
    monthly.set_index("date")["rating"]
)




st.subheader(
    "Average Rating by ChatGPT Version"
)

version_avg = (
    filtered_df
    .groupby("version")["rating"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(version_avg)



filtered_df["review_length_calculated"] = (
    filtered_df["review"]
    .astype(str)
    .str.len()
)

st.subheader("Review Length by Sentiment")

fig, ax = plt.subplots()

sns.boxplot(
    data=filtered_df,
    x="sentiment",
    y="review_length_calculated",
    ax=ax
)

st.pyplot(fig)




st.subheader(
    "Most Common Words in Positive Reviews"
)

positive_text = " ".join(
    filtered_df[
        filtered_df["sentiment"] == "Positive"
    ]["review"].astype(str)
)

if positive_text.strip():

    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white"
    ).generate(positive_text)

    fig, ax = plt.subplots()

    ax.imshow(wc)
    ax.axis("off")

    st.pyplot(fig)






    st.subheader(
    "Most Common Words in Negative Reviews"
)

negative_text = " ".join(
    filtered_df[
        filtered_df["sentiment"] == "Negative"
    ]["review"].astype(str)
)

if negative_text.strip():

    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white"
    ).generate(negative_text)

    fig, ax = plt.subplots()

    ax.imshow(wc)
    ax.axis("off")

    st.pyplot(fig)







    st.sidebar.header("Predict Sentiment")

user_review = st.sidebar.text_area(
    "Enter a review:"
)





if st.sidebar.button("Predict Sentiment"):

    if user_review.strip():

        transformed_text = tfidf.transform(
            [user_review]
        )

        prediction = model.predict(
            transformed_text
        )[0]

        st.sidebar.success(
            f"Predicted Sentiment: {prediction}"
        )

    else:

        st.sidebar.warning(
            "Please enter a review."
        )








        tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🔍 Sentiment Analysis",
    "📈 Trends",
    "🤖 Prediction"
])

        




