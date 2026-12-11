
# Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

## Project Overview
Shopper Spectrum is a Machine Learning based e-commerce analytics project. It helps businesses understand customer purchasing behaviour, segment customers and recommend similar products.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Main Features
1. Customer Segmentation using RFM Analysis and K-Means Clustering.
2. Product Recommendations using Item-Based Collaborative Filtering.
3. Customer segment prediction using Recency, Frequency and Monetary values.
4. Interactive Streamlit Dashboard.
5. Sales and product analysis.

## Dataset
Online Retail Transaction Dataset containing:
- Invoice Number
- Product Description
- Quantity
- Invoice Date
- Unit Price
- Customer ID
- Country

## Project Structure
```text
shopper__spectrum/
├── data/
├── models/
├── notebooks/
├── outputs/
├── prepare_data.py
├── train_models.py
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the data:

```bash
python prepare_data.py
```

Train machine learning models:

```bash
python train_models.py
```

Run Streamlit:

```bash
streamlit run app.py
```

## Project Outcome
The system provides customer segmentation, product recommendations and an interactive business analytics dashboard.

## Author
Azmal Khan
BCA Third Year
