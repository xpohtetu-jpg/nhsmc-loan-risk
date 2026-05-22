import pickle
import numpy as np
import pandas as pd
import os
from flask import Flask, request, render_template

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

with open(os.path.join(MODELS_DIR, 'xgboost.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'shap_explainer.pkl'), 'rb') as f:
    explainer = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'feature_columns.pkl'), 'rb') as f:
    feature_columns = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'feature_medians.pkl'), 'rb') as f:
    feature_medians = pickle.load(f)

FEATURE_LABELS = {
    'loan_amnt': 'Loan Amount',
    'annual_inc': 'Annual Income',
    'emp_length': 'Employment Length',
    'dti': 'Debt-to-Income Ratio',
    'open_acc': 'Open Credit Lines',
    'pub_rec': 'Derogatory Marks',
    'revol_util': 'Credit Card Utilization',
    'credit_history_years': 'Credit History Length',
    'delinq_2yrs': 'Late Payments (Last 2 Years)',
    'inq_last_6mths': 'Recent Credit Applications',
    'total_acc': 'Total Credit Accounts',
    'mort_acc': 'Mortgage Accounts',
    'home_ownership_MORTGAGE': 'Home Ownership (Mortgage)',
    'home_ownership_NONE': 'Home Ownership (None)',
    'home_ownership_OTHER': 'Home Ownership (Other)',
    'home_ownership_OWN': 'Home Ownership (Own)',
    'home_ownership_RENT': 'Home Ownership (Rent)',
    'purpose_credit_card': 'Loan Purpose: Credit Card',
    'purpose_debt_consolidation': 'Loan Purpose: Debt Consolidation',
    'purpose_educational': 'Loan Purpose: Education',
    'purpose_home_improvement': 'Loan Purpose: Home Improvement',
    'purpose_house': 'Loan Purpose: House',
    'purpose_major_purchase': 'Loan Purpose: Major Purchase',
    'purpose_medical': 'Loan Purpose: Medical',
    'purpose_moving': 'Loan Purpose: Moving',
    'purpose_other': 'Loan Purpose: Other',
    'purpose_renewable_energy': 'Loan Purpose: Renewable Energy',
    'purpose_small_business': 'Loan Purpose: Small Business',
    'purpose_vacation': 'Loan Purpose: Vacation',
    'purpose_wedding': 'Loan Purpose: Wedding',
}

EMP_MAP = {
    '0': 0, '1': 1, '2': 2, '3': 3, '4': 4,
    '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
    '10': 10, 'unknown': -1
}

OPTIONAL_FEATURES = ['delinq_2yrs', 'inq_last_6mths', 'total_acc', 'mort_acc']


def get_risk_tier(prob):
    if prob < 0.15:
        return 'Low', '#27ae60'
    elif prob < 0.40:
        return 'Medium', '#f39c12'
    elif prob < 0.70:
        return 'High', '#e67e22'
    else:
        return 'Critical', '#e74c3c'


def _f(form, key, default=0.0):
    """Float-parse a form field, treating empty/missing as default."""
    v = form.get(key, '').strip()
    try:
        return float(v) if v else float(default)
    except ValueError:
        return float(default)


def preprocess_input(form):
    row = {col: False for col in feature_columns}

    row['loan_amnt'] = _f(form, 'loan_amnt')
    row['annual_inc'] = _f(form, 'annual_inc')
    row['emp_length'] = EMP_MAP.get(form.get('emp_length', 'unknown'), -1)
    monthly_income = row['annual_inc'] / 12
    monthly_debt = _f(form, 'monthly_debt')
    row['dti'] = (monthly_debt / monthly_income * 100) if monthly_income > 0 else 0
    row['open_acc'] = _f(form, 'open_acc')
    row['pub_rec'] = _f(form, 'pub_rec')

    # Credit utilization: prefer auto-compute from balance + limit; fall back to direct %.
    util_raw = form.get('revol_util', '').strip()
    bal_raw = form.get('cc_balance', '').strip()
    lim_raw = form.get('cc_limit', '').strip()
    if bal_raw and lim_raw:
        limit = float(lim_raw)
        row['revol_util'] = (float(bal_raw) / limit * 100) if limit > 0 else 0
    elif util_raw:
        row['revol_util'] = float(util_raw)
    else:
        row['revol_util'] = feature_medians.get('revol_util', 0)

    row['credit_history_years'] = _f(form, 'credit_history_years')

    # Optional-recommended: impute with training median if left blank
    for feat in OPTIONAL_FEATURES:
        val = form.get(feat, '').strip()
        try:
            row[feat] = float(val) if val else feature_medians[feat]
        except ValueError:
            row[feat] = feature_medians[feat]

    home_col = f"home_ownership_{form.get('home_ownership', '')}"
    if home_col in row:
        row[home_col] = True

    purpose_col = f"purpose_{form.get('purpose', '')}"
    if purpose_col in row:
        row[purpose_col] = True

    return pd.DataFrame([row])[feature_columns]


def get_suggestions(top_factors, credit_score=None, int_rate=None):
    suggestions = []

    if credit_score is not None:
        if credit_score < 580:
            suggestions.append(
                f"Your credit score ({credit_score}) is in the Poor range. "
                "Focus on paying every bill on time and reducing credit card balances to build it up."
            )
        elif credit_score < 670:
            suggestions.append(
                f"Your credit score ({credit_score}) is Fair. "
                "You may qualify for loans but at higher rates. Aim for 670+ for better terms."
            )
        elif credit_score < 740:
            suggestions.append(
                f"Your credit score ({credit_score}) is Good — "
                "keep paying on time to push it into the Very Good range."
            )
        else:
            suggestions.append(
                f"Your credit score ({credit_score}) is Very Good or Excellent — "
                "a strong positive for any loan application."
            )

    if int_rate is not None:
        if int_rate > 20:
            suggestions.append(
                f"The offered rate ({int_rate:.1f}%) is quite high. "
                "Improving your credit score or lowering your DTI could help you qualify for a better rate."
            )
        elif int_rate > 12:
            suggestions.append(
                f"Your offered rate ({int_rate:.1f}%) is moderate. "
                "Shopping around with multiple lenders may get you a better deal."
            )

    for feat, shap_val, value in top_factors:
        if shap_val > 0:
            if feat == 'loan_amnt':
                suggestions.append(
                    f"Your loan amount (${value:,.0f}) is increasing your risk. "
                    "Consider requesting a smaller amount."
                )
            elif feat == 'dti':
                suggestions.append(
                    f"Your debt-to-income ratio ({value:.1f}%) is high. "
                    "Paying down existing debts before applying will help significantly."
                )
            elif feat == 'annual_inc':
                suggestions.append(
                    "Your income level is a risk factor. "
                    "Additional income sources could strengthen your application."
                )
            elif feat == 'pub_rec':
                suggestions.append(
                    f"You have {int(value)} derogatory mark(s) on record. "
                    "Work with creditors to resolve these before applying."
                )
            elif feat == 'revol_util':
                suggestions.append(
                    f"Your credit utilization ({value:.0f}%) is elevated. "
                    "Paying down credit card balances to below 30% is one of the fastest ways to improve your profile."
                )
            elif feat == 'open_acc':
                suggestions.append(
                    "Having many open credit lines increases perceived risk. "
                    "Avoid opening new accounts before applying."
                )
            elif feat == 'emp_length':
                suggestions.append(
                    "A shorter employment history increases risk. "
                    "Staying at your current job longer will help over time."
                )
            elif feat == 'delinq_2yrs':
                suggestions.append(
                    f"You have {int(value)} recent late payment(s) on record. "
                    "Lenders treat recent delinquencies as a significant red flag — "
                    "consistent on-time payments from here will improve this over time."
                )
            elif feat == 'inq_last_6mths':
                suggestions.append(
                    f"You have {int(value)} recent credit application(s). "
                    "Multiple hard inquiries signal you may be actively seeking credit, "
                    "which lenders view cautiously. Avoid applying for new credit before this loan."
                )
            elif feat == 'total_acc':
                suggestions.append(
                    "A limited total credit history may reduce lender confidence. "
                    "Building more varied credit experience (e.g. a secured card) over time will help."
                )
            elif 'home_ownership' in feat:
                suggestions.append(
                    "Your home ownership status is a risk factor. "
                    "Owning a home typically signals more financial stability to lenders."
                )
            elif 'purpose' in feat:
                suggestions.append(
                    "This loan purpose is associated with higher default rates in historical data. "
                    "Lenders may view it as higher risk."
                )
        else:
            if feat == 'credit_history_years':
                suggestions.append(
                    f"Your credit history ({value:.0f} years) is a positive factor — "
                    "keep maintaining good credit habits."
                )
            elif feat == 'annual_inc':
                suggestions.append(
                    "Your income is working in your favor. "
                    "Maintaining or growing it will keep your profile strong."
                )
            elif feat == 'dti':
                suggestions.append(
                    f"Your debt-to-income ratio ({value:.1f}%) is helping your application. Keep it low."
                )
            elif feat == 'revol_util':
                suggestions.append(
                    f"Your credit utilization ({value:.0f}%) is healthy. "
                    "Staying below 30% is ideal for a strong credit profile."
                )
            elif feat == 'mort_acc':
                suggestions.append(
                    "Having mortgage experience is viewed positively — "
                    "it shows you can responsibly manage significant long-term debt."
                )
            elif feat == 'total_acc':
                suggestions.append(
                    f"Your broad credit history ({int(value)} accounts) is a positive signal of experience managing multiple types of credit."
                )

    return suggestions[:5]


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        input_df = preprocess_input(request.form)
        prob = float(model.predict_proba(input_df)[0][1])
        tier, color = get_risk_tier(prob)

        shap_vals = explainer(input_df)
        sv = shap_vals.values[0]

        top_indices = np.argsort(np.abs(sv))[::-1][:5]
        top_factors = []
        for i in top_indices:
            feat = feature_columns[i]
            label = FEATURE_LABELS.get(feat, feat)
            direction = 'increases' if sv[i] > 0 else 'decreases'
            top_factors.append({
                'label': label,
                'shap': float(sv[i]),
                'direction': direction,
                'value': float(input_df.iloc[0][feat]),
                'feat': feat,
            })

        credit_score_raw = request.form.get('credit_score', '').strip()
        int_rate_raw = request.form.get('int_rate', '').strip()
        credit_score = int(credit_score_raw) if credit_score_raw else None
        int_rate = float(int_rate_raw) if int_rate_raw else None

        suggestions = get_suggestions(
            [(f['feat'], f['shap'], f['value']) for f in top_factors],
            credit_score, int_rate
        )

        result = {
            'probability': f"{prob * 100:.1f}",
            'tier': tier,
            'color': color,
            'factors': top_factors,
            'suggestions': suggestions,
        }

    return render_template('index.html', result=result)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
