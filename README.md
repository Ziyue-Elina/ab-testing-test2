# ab-test-analyzer

Hi! This is a pure Python **A/B Testing & Experimentation Analyzer** built with `pandas`, `scipy`, `plotly`, and `streamlit`. It comes pre-loaded with a real TikTok engagement dataset (500 videos) and also lets you upload your own CSV file.

## What You Can Do With It

1. **Test Any Two Groups**: Compare Short (<30s) vs. Long (>=30s) videos, Verified vs. Non-Verified creators, or any 2-group column from your own CSV.
2. **See Real Statistical Results**: Automatically runs Welch's t-test, Mann-Whitney U test, and calculates the confidence interval for the difference.
3. **Play With Interactive Sliders**: Adjust the significance level ($\alpha$), baseline rate, MDE, and statistical power to plan how many users your next experiment needs.

## Project Files

```text
ab-test-analyzer/
├── app.py                  # Streamlit dashboard
├── src/
│   └── ab_stats.py         # Pure Python statistical tests & sample size math
├── data/
│   └── tiktok_ab_data.csv  # Cleaned TikTok engagement dataset (500 rows)
├── GLOSSARY.md             # Plain-English definitions of A/B testing terms
└── requirements.txt        # Python dependencies
```

## Run It Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
