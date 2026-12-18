
from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).resolve().parent

DATA = BASE / "data" / "Resume.csv"
JOB_FILE = BASE / "job_description.txt"
OUT = BASE / "outputs"

OUT.mkdir(exist_ok=True)

print("=" * 65)
print("       TASK 3 - RESUME SCREENING SYSTEM")
print("=" * 65)

if not DATA.exists():
    raise FileNotFoundError(
        f"Resume dataset not found: {DATA}"
    )

if not JOB_FILE.exists():
    raise FileNotFoundError(
        f"Job description not found: {JOB_FILE}"
    )

df = pd.read_csv(DATA)

df.columns = df.columns.str.strip()

required_columns = ["ID", "Resume_str", "Category"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

df = df.dropna(subset=["Resume_str"]).copy()

df["Resume_str"] = df["Resume_str"].astype(str)

if df.empty:
    raise ValueError("No valid resumes found.")

print(f"\nTotal resumes loaded: {len(df)}")

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"<[^>]+>", " ", text)

   
    text = text.replace("scikit-learn", "scikit learn")

    text = re.sub(r"[^a-z0-9+#. ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["clean_resume"] = df["Resume_str"].apply(clean_text)




job_description = JOB_FILE.read_text(
    encoding="utf-8"
)

clean_job = clean_text(job_description)

if not clean_job:
    raise ValueError("Job description is empty.")

print("Job description loaded successfully.")



skills = [
    "python",
    "sql",
    "machine learning",
    "pandas",
    "numpy",
    "scikit learn",
    "data analysis",
    "problem solving",
    "communication"
]


def extract_skills(text):

    found = []

    for skill in skills:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            found.append(skill)

    return found


required_skills = extract_skills(clean_job)

print("\nRequired Skills:")

for skill in required_skills:
    print("-", skill)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

all_text = df["clean_resume"].tolist() + [clean_job]

matrix = vectorizer.fit_transform(all_text)

resume_vectors = matrix[:-1]

job_vector = matrix[-1]

print("\nTF-IDF vectorization completed.")


similarities = cosine_similarity(
    resume_vectors,
    job_vector
).flatten()

df["Similarity_Score"] = similarities * 100


def match_skills(resume_text):

    matched = []

    for skill in required_skills:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, resume_text):
            matched.append(skill)

    return matched


df["Matched_Skills_List"] = df["clean_resume"].apply(
    match_skills
)

def find_missing_skills(matched):

    return [
        skill for skill in required_skills
        if skill not in matched
    ]


df["Missing_Skills_List"] = df[
    "Matched_Skills_List"
].apply(find_missing_skills)


df["Matched_Skills"] = df[
    "Matched_Skills_List"
].apply(lambda x: ", ".join(x))


df["Missing_Skills"] = df[
    "Missing_Skills_List"
].apply(lambda x: ", ".join(x))


if required_skills:

    df["Skill_Match_Score"] = (
        df["Matched_Skills_List"].apply(len)
        / len(required_skills)
    ) * 100

else:

    df["Skill_Match_Score"] = 0.0



if required_skills:

    df["Overall_Score"] = (
        0.70 * df["Similarity_Score"]
        + 0.30 * df["Skill_Match_Score"]
    )

else:

    df["Overall_Score"] = df["Similarity_Score"]


df = df.sort_values(
    by="Overall_Score",
    ascending=False
).reset_index(drop=True)

df["Rank"] = range(1, len(df) + 1)

result = df[
    [
        "Rank",
        "ID",
        "Category",
        "Similarity_Score",
        "Skill_Match_Score",
        "Overall_Score",
        "Matched_Skills",
        "Missing_Skills"
    ]
].copy()

score_columns = [
    "Similarity_Score",
    "Skill_Match_Score",
    "Overall_Score"
]

result[score_columns] = result[score_columns].round(2)

result.to_csv(
    OUT / "candidate_ranking.csv",
    index=False
)


top = result.head(10).copy()

print("\nTOP 10 CANDIDATES")
print("-" * 65)

print(top.to_string(index=False))



skill_analysis = top[
    [
        "Rank",
        "ID",
        "Category",
        "Overall_Score",
        "Matched_Skills",
        "Missing_Skills"
    ]
].copy()

skill_analysis.to_csv(
    OUT / "top_candidate_skill_analysis.csv",
    index=False
)



graph_data = top.sort_values(
    by="Overall_Score",
    ascending=True
)

plt.figure(figsize=(12, 7))

bars = plt.barh(
    graph_data["ID"].astype(str),
    graph_data["Overall_Score"],
    color="#2874A6",
    edgecolor="#163A5F",
    height=0.65
)

plt.title(
    "Top 10 Resume Screening Scores",
    fontsize=17,
    fontweight="bold",
    pad=18
)

plt.xlabel(
    "Overall Candidate Score (%)",
    fontsize=12,
    fontweight="bold"
)

plt.ylabel(
    "Candidate Resume ID",
    fontsize=12,
    fontweight="bold"
)

plt.xlim(0, 110)

plt.xticks(range(0, 101, 10))

plt.grid(
    axis="x",
    linestyle="--",
    alpha=0.35
)

for bar, score in zip(
    bars,
    graph_data["Overall_Score"]
):

    plt.text(
        bar.get_width() + 1,
        bar.get_y() + bar.get_height() / 2,
        f"{score:.2f}%",
        va="center",
        fontsize=10,
        fontweight="bold"
    )

plt.tight_layout()

plt.savefig(
    OUT / "candidate_ranking.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\n" + "=" * 65)

print("SAVED OUTPUT FILES")

print("1. candidate_ranking.csv")
print("2. candidate_ranking.png")
print("3. top_candidate_skill_analysis.csv")

print("\nTotal Candidates Processed:", len(result))

print("\nGraph generated successfully.")

print("\nTASK 3 COMPLETED SUCCESSFULLY.")

print(
    "\nNote: This is an educational resume similarity "
    "and ranking demonstration, not a hiring decision tool."
)

print("=" * 65)
