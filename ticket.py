import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
df = pd.read_csv("resume_data.csv")
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace('\ufeff', '', regex=False)

print("Dataset Loaded Successfully!")
print("\nDataset Shape:", df.shape)
df["skills"] = df["skills"].fillna("")
df["skills_required"] = df["skills_required"].fillna("")
df["job_position_name"] = df["job_position_name"].fillna("Unknown")
vectorizer = TfidfVectorizer()

resume_vectors = vectorizer.fit_transform(df["skills"])
job_vectors = vectorizer.transform(df["skills_required"])
similarity = cosine_similarity(resume_vectors, job_vectors)

df["Match Score (%)"] = similarity.diagonal() * 100
df = df.sort_values(by="Match Score (%)", ascending=False)

print("\n==============================")
print("TOP 10 RANKED CANDIDATES")
print("==============================")

print(df[[
    "job_position_name",
    "Match Score (%)"
]].head(10))

df.to_csv("Ranked_Resume_Output.csv", index=False)

print("\nRanked Resume Output Saved Successfully!")
top10 = df.head(10)

plt.figure(figsize=(10,6))

plt.barh(
    top10["job_position_name"],
    top10["Match Score (%)"]
)

plt.xlabel("Match Score (%)")
plt.ylabel("Job Position")
plt.title("Top 10 Resume Match Scores")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))

plt.hist(
    df["Match Score (%)"],
    bins=20
)

plt.xlabel("Match Score (%)")
plt.ylabel("Number of Candidates")
plt.title("Distribution of Resume Match Scores")

plt.tight_layout()
plt.show()

all_skills = " ".join(df["skills"]).split()

counter = Counter(all_skills)

top_skills = counter.most_common(10)

skill_names = [i[0] for i in top_skills]
skill_counts = [i[1] for i in top_skills]

plt.figure(figsize=(10,5))

plt.bar(skill_names, skill_counts)

plt.xticks(rotation=45)

plt.xlabel("Skills")
plt.ylabel("Frequency")
plt.title("Top 10 Most Common Skills")

plt.tight_layout()
plt.show()
print("\n==============================")
print("PROJECT SUMMARY")
print("==============================")

print("Total Candidates :", len(df))
print("Highest Match Score :", round(df['Match Score (%)'].max(),2))
print("Average Match Score :", round(df['Match Score (%)'].mean(),2))
print("Lowest Match Score :", round(df['Match Score (%)'].min(),2))
print("\nProject Completed Successfully!")