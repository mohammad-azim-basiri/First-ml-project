
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import gradio as gr

sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'Tahoma'  # برای پشتیبانی بهتر از فارسی 

print("پروژه تشخیص سرطان پستان - شروع ...")

# ───────────────────────────────────────────────
# بخش ۱: بارگذاری داده + EDA کامل ( ۶ نمودار)
# ───────────────────────────────────────────────
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target  # 0 = Malignant, 1 = Benign
df['class_name'] = df['target'].map({0: 'Malignant', 1: 'Benign'})

print("\nData dimentionality:", df.shape)
print("\nclass distribution\n", df['class_name'].value_counts(normalize=True).round(3) * 100, "%")

# ذخیره آمار توصیفی برای گزارش
df.describe().round(3).to_csv("eda_describe.csv")

# نمودار ۱: توزیع کلاس‌ها (Countplot)
plt.figure(figsize=(7, 5))
sns.countplot(x='class_name', data=df, palette='Set2')
plt.title('eda_01_class_distribution (Malignant vs Benign)')
plt.xlabel('class')
plt.ylabel('Number of sample')
plt.savefig('eda_01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# نمودار ۲: Heatmap همبستگی (بالاترین همبستگی‌ها)
corr = df.corr(numeric_only=True).abs()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap='YlOrRd', annot=False, linewidths=0.5)
plt.title('eda_02_correlation_heatmap')
plt.savefig('eda_02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# نمودار ۳: Boxplot سه ویژگی مهم بر اساس کلاس
key_feats = ['worst radius', 'worst concave points', 'mean perimeter']
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, feat in enumerate(key_feats):
    sns.boxplot(x='class_name', y=feat, data=df, ax=axes[i], palette='Set2')
    axes[i].set_title(feat)
    axes[i].set_xlabel('class')
    axes[i].set_ylabel(feat)
plt.tight_layout()
plt.savefig('eda_03_boxplot_important_features.png', dpi=150, bbox_inches='tight')
plt.close()

# نمودار ۴: Violin plot برای worst area
plt.figure(figsize=(8, 6))
sns.violinplot(x='class_name', y='worst area', data=df, palette='Set2', inner='quartile')
plt.title('نمودار ۴ - توزیع worst area بر اساس کلاس (Violin Plot)')
plt.xlabel('کلاس')
plt.ylabel('worst area')
plt.savefig('eda_04_violin_worst_area.png', dpi=150, bbox_inches='tight')
plt.close()

# نمودار ۵: Scatter plot دو ویژگی با همبستگی بالا + رنگ‌بندی کلاس
plt.figure(figsize=(9, 7))
sns.scatterplot(x='mean radius', y='mean perimeter', hue='class_name', data=df, palette='Set1', alpha=0.7)
plt.title('نمودار ۵ - رابطه mean radius و mean perimeter بر اساس کلاس')
plt.xlabel('mean radius')
plt.ylabel('mean perimeter')
plt.legend(title='class')
plt.savefig('eda_05_scatter_radius_perimeter.png', dpi=150, bbox_inches='tight')
plt.close()

# نمودار ۶: Histogram + KDE برای mean area تفکیک‌شده بر اساس کلاس
plt.figure(figsize=(9, 6))
sns.histplot(data=df, x='mean area', hue='class_name', kde=True, palette='Set2', bins=30, alpha=0.6)
plt.title('نمودار ۶ - توزیع mean area بر اساس کلاس (Histogram + KDE)')
plt.xlabel('mean area')
plt.ylabel('تعداد / چگالی')
plt.savefig('eda_06_histogram_mean_area_by_class.png', dpi=150, bbox_inches='tight')
plt.close()

print(" ۶ نمودار EDA تولید و ذخیره شد (eda_01 تا eda_06).")

# ───────────────────────────────────────────────
# بقیه کد (پیش‌پردازش، مدل‌ها، ارزیابی، ذخیره، Gradio)
# ───────────────────────────────────────────────

# تقسیم داده‌ها
X = df.drop(['target', 'class_name'], axis=1)
y = df['target']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)

# مدل‌ها
models = {}
lr = LogisticRegression(solver='lbfgs', C=1.0, max_iter=2000, class_weight='balanced', random_state=42)
lr.fit(X_train_res, y_train_res)
models['Logistic Regression'] = lr

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    {'n_estimators': [100, 200], 'max_depth': [None, 10, 15], 'class_weight': ['balanced', None]},
    cv=5, scoring='f1', n_jobs=-1
)
rf_grid.fit(X_train_res, y_train_res)
models['Random Forest'] = rf_grid.best_estimator_

print("بهترین پارامترهای RF:", rf_grid.best_params_)


# ارزیابی
results = []
def evaluate_model(model, X, y, name):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    metrics = {
        'Model': name,
        'Accuracy': accuracy_score(y, pred),
        'Precision': precision_score(y, pred),
        'Recall': recall_score(y, pred),
        'F1-score': f1_score(y, pred),
        'ROC-AUC': roc_auc_score(y, prob)
    }
    results.append(metrics)

    # Confusion Matrix
    cm = confusion_matrix(y, pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Malignant','Benign'], yticklabels=['Malignant','Benign'])
    plt.title(f'Confusion Matrix - {name}')
    plt.savefig(f'cm_{name.replace(" ","_")}.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(y, prob)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC = {metrics["ROC-AUC"]:.4f}')
    plt.plot([0,1],[0,1],'k--')
    plt.title(f'ROC Curve - {name}')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'roc_{name.replace(" ","_")}.png', dpi=150, bbox_inches='tight')
    plt.close()

for name, mdl in models.items():
    evaluate_model(mdl, X_test_sc, y_test, name)

pd.DataFrame(results).round(4).to_csv('final_results.csv', index=False)

# ذخیره مدل‌ها
joblib.dump(scaler, 'scaler.pkl')
for n, m in models.items():
    joblib.dump(m, f'model_{n.replace(" ","_")}.pkl')



def predict_cancer(*feature_values):
    input_array = np.array([feature_values], dtype=float)
    scaled_input = scaler.transform(input_array)
    
    # استفاده از مدل Logistic Regression (به عنوان مدل نهایی)
    pred = models["Logistic Regression"].predict(scaled_input)[0]
    prob = models["Logistic Regression"].predict_proba(scaled_input)[0, 1]
    
    result = "خوش‌خیم (Benign)" if pred == 1 else "بدخیم (Malignant)"
    return f"نتیجه: {result}\nاحتمال خوش‌خیم بودن: {prob:.2%}"

# رابط Gradio
with gr.Blocks(title="تشخیص سرطان پستان") as demo:
    gr.Markdown("# سیستم تشخیص بدخیم/خوش‌خیم بودن تومور پستان")
    gr.Markdown("لطفاً مقادیر ۳۰ ویژگی را وارد کنید (می‌توانید از نمونه‌های داده تست استفاده کنید)")
    
    inputs = [gr.Number(label=feat, value=0.0) for feat in data.feature_names]
    
    output_text = gr.Textbox(label="نتیجه پیش‌بینی", lines=3)
    
    gr.Button("پیش‌بینی").click(
        fn=predict_cancer,
        inputs=inputs,
        outputs=output_text
    )

demo.launch(inbrowser=True, share=True)
