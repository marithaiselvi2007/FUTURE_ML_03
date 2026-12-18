# Resume / Candidate Screening System

## Objective
This project compares resume text with a job description
and ranks resumes using text similarity.

## Tools
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
Resume Dataset from Kaggle.

## Workflow
1. Load resume dataset.
2. Clean resume text.
3. Read job description.
4. Extract required skills.
5. Convert text into TF-IDF features.
6. Calculate cosine similarity.
7. Rank resumes by similarity score.
8. Identify matched and missing skills.
9. Save ranking results and graph.

## Outputs
- candidate_ranking.csv
- candidate_ranking.png

## Run
pip install -r requirements.txt
python main.py

## Note
This project is an educational demonstration.
Similarity scores should not be used as the only
basis for real recruitment decisions.