# Motor Claim Predictor — Case Study 31

A Streamlit demonstration app for the Indian motor claim prediction project.

## Files
- `app.py` — Streamlit interface and prediction code
- `gradient_boosting_model.joblib` — trained Gradient Boosting model
- `requirements.txt` — package versions

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload these three files to the root of your GitHub repository.
2. In Streamlit Community Cloud, choose **New app**.
3. Select your repository, branch, and `app.py` as the main file.
4. Click **Deploy**.

The model file was saved with scikit-learn 1.6.1, so keep that version in `requirements.txt`.

## Note
This is an academic demonstration trained on an illustrative dataset. Its predictions are not actual insurance decisions or guarantees.
