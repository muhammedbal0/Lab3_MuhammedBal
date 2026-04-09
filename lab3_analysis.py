# =============================================================================
# LAB 3: Logistic Regression vs Linear Regression Performans Karşılaştırması
# =============================================================================
# Veri Seti: Social_Network_Ads.csv
# Özellikler: Age, EstimatedSalary
# Hedef: Purchased (0/1)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # Ekransız ortam desteği
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             classification_report)

import os, warnings
warnings.filterwarnings('ignore')

# Çıktı klasörü
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1) VERİ ÖN İŞLEME
# =============================================================================
print("=" * 70)
print("1) VERİ ÖN İŞLEME")
print("=" * 70)

# Veri setini yükle
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'Social_Network_Ads.csv'))
print(f"\nVeri seti boyutu: {df.shape}")
print(f"\nİlk 5 satır:\n{df.head()}")
print(f"\nVeri tipleri:\n{df.dtypes}")
print(f"\nEksik değerler:\n{df.isnull().sum()}")

# Gereksiz sütunları kaldır (User ID, Gender)
df.drop(['User ID', 'Gender'], axis=1, inplace=True)
print(f"\nGereksiz sütunlar kaldırıldıktan sonra:\n{df.head()}")

# X ve y olarak ayır
X = df[['Age', 'EstimatedSalary']].values
y = df['Purchased'].values

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"Sınıf dağılımı: 0 -> {(y == 0).sum()}, 1 -> {(y == 1).sum()}")

# Train-test split (%75 train, %25 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)
print(f"\nTrain seti boyutu: {X_train.shape[0]}")
print(f"Test seti boyutu:  {X_test.shape[0]}")

# Feature scaling (StandardScaler)
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled  = sc.transform(X_test)

print("\nFeature scaling uygulandı (StandardScaler).")
print(f"X_train ölçeklenmiş ortalama: {X_train_scaled.mean(axis=0).round(4)}")
print(f"X_train ölçeklenmiş std:      {X_train_scaled.std(axis=0).round(4)}")


# =============================================================================
# 2) LOGISTIC REGRESSION MODELİ
# =============================================================================
print("\n" + "=" * 70)
print("2) LOGISTIC REGRESSION MODELİ")
print("=" * 70)

log_reg = LogisticRegression(random_state=0)
log_reg.fit(X_train_scaled, y_train)

y_pred_log = log_reg.predict(X_test_scaled)

acc_log  = accuracy_score(y_test, y_pred_log)
cm_log   = confusion_matrix(y_test, y_pred_log)
prec_log = precision_score(y_test, y_pred_log)
rec_log  = recall_score(y_test, y_pred_log)
f1_log   = f1_score(y_test, y_pred_log)

print(f"\nAccuracy  : {acc_log:.4f}")
print(f"Precision : {prec_log:.4f}")
print(f"Recall    : {rec_log:.4f}")
print(f"F1-Score  : {f1_log:.4f}")
print(f"\nConfusion Matrix:\n{cm_log}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_log)}")


# =============================================================================
# 3) LINEAR REGRESSION MODELİ
# =============================================================================
print("\n" + "=" * 70)
print("3) LINEAR REGRESSION MODELİ")
print("=" * 70)

lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

y_pred_lin_raw = lin_reg.predict(X_test_scaled)

# Ham çıktı istatistikleri
print(f"\nLinear Regression ham çıktı istatistikleri:")
print(f"  Min : {y_pred_lin_raw.min():.4f}")
print(f"  Max : {y_pred_lin_raw.max():.4f}")
print(f"  Mean: {y_pred_lin_raw.mean():.4f}")
print(f"  [0,1] aralığı dışındaki tahmin sayısı: "
      f"{((y_pred_lin_raw < 0) | (y_pred_lin_raw > 1)).sum()}")

# 0.5 threshold ile sınıfa çevir
y_pred_lin = (y_pred_lin_raw >= 0.5).astype(int)

acc_lin  = accuracy_score(y_test, y_pred_lin)
cm_lin   = confusion_matrix(y_test, y_pred_lin)
prec_lin = precision_score(y_test, y_pred_lin)
rec_lin  = recall_score(y_test, y_pred_lin)
f1_lin   = f1_score(y_test, y_pred_lin)

print(f"\nAccuracy  : {acc_lin:.4f}")
print(f"Precision : {prec_lin:.4f}")
print(f"Recall    : {rec_lin:.4f}")
print(f"F1-Score  : {f1_lin:.4f}")
print(f"\nConfusion Matrix:\n{cm_lin}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_lin)}")


# =============================================================================
# 4) KARŞILAŞTIRMA ANALİZİ
# =============================================================================
print("\n" + "=" * 70)
print("4) KARŞILAŞTIRMA ANALİZİ")
print("=" * 70)

comparison = pd.DataFrame({
    'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Logistic Regression': [acc_log, prec_log, rec_log, f1_log],
    'Linear Regression':   [acc_lin, prec_lin, rec_lin, f1_lin]
})
print(f"\n{comparison.to_string(index=False)}")

print("""
YORUM:
─────
1. Hangi model daha iyi performans gösterdi?
   → Logistic Regression, tüm metriklerde Linear Regression'dan daha iyi
     performans göstermiştir. Bunun temel nedeni Logistic Regression'ın
     sınıflandırma problemleri için özel olarak tasarlanmış olmasıdır.

2. Linear Regression neden bu problem için uygun olmayabilir?
   → Linear Regression sürekli (continuous) bir çıktı üretir, yani tahmin
     değerleri 0 ile 1 arasında sınırlı kalmaz. Negatif değerler veya 1'den
     büyük değerler üretebilir. Bu, olasılık olarak yorumlanamaz ve
     sınıflandırma kararlarını zorlaştırır.

3. Logistic Regression neden daha doğru sonuç verdi?
   → Logistic Regression, sigmoid fonksiyonu kullanarak çıktıyı [0,1]
     aralığına sıkıştırır. Bu sayede çıktı doğrudan olasılık olarak
     yorumlanabilir. Ayrıca, sınıflandırma problemlerinin doğasına uygun
     bir kayıp fonksiyonu (cross-entropy / log loss) optimize eder.

4. Linear modelin çıktılarının problemli olmasının sebebi nedir?
   → Linear Regression, MSE (Mean Squared Error) minimize eder ve çıktı
     herhangi bir aralıkta olabilir. Sınıflandırma problemlerinde hedef
     değişken ikili (0/1) olduğundan, doğrusal bir fonksiyonla bu ilişkiyi
     doğru modellemek mümkün değildir. Özellikle: karar sınırı doğrusal
     olsa bile, tahmin değerlerinin yorumlanabilirliği kaybolur.
""")


# =============================================================================
# 5) BONUS: GÖRSELLEŞTİRME
# =============================================================================
print("\n" + "=" * 70)
print("5) BONUS: GÖRSELLEŞTİRME")
print("=" * 70)


def plot_decision_boundary(X_set, y_set, classifier, title, filename,
                           is_linear=False, scaler=None):
    """Decision boundary çizen yardımcı fonksiyon."""
    X1_min, X1_max = X_set[:, 0].min() - 1, X_set[:, 0].max() + 1
    X2_min, X2_max = X_set[:, 1].min() - 1, X_set[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(X1_min, X1_max, 0.01),
                           np.arange(X2_min, X2_max, 0.01))
    grid_input = np.array([xx1.ravel(), xx2.ravel()]).T

    if is_linear:
        Z = (classifier.predict(grid_input) >= 0.5).astype(int)
    else:
        Z = classifier.predict(grid_input)
    Z = Z.reshape(xx1.shape)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.contourf(xx1, xx2, Z, alpha=0.3,
                cmap=ListedColormap(('#FF6B6B', '#4ECDC4')))
    ax.set_xlim(xx1.min(), xx1.max())
    ax.set_ylim(xx2.min(), xx2.max())

    colors = ['#E63946', '#2A9D8F']
    labels = ['Purchased = 0', 'Purchased = 1']
    for i, color in enumerate(colors):
        ax.scatter(X_set[y_set == i, 0], X_set[y_set == i, 1],
                   c=color, label=labels[i], edgecolors='k',
                   s=40, alpha=0.8)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Age (scaled)', fontsize=12)
    ax.set_ylabel('Estimated Salary (scaled)', fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Kaydedildi: {filepath}")


# --- Decision Boundary: Logistic Regression (Train) ---
plot_decision_boundary(X_train_scaled, y_train, log_reg,
                       'Logistic Regression — Decision Boundary (Train)',
                       '1_logistic_train_boundary.png')

# --- Decision Boundary: Logistic Regression (Test) ---
plot_decision_boundary(X_test_scaled, y_test, log_reg,
                       'Logistic Regression — Decision Boundary (Test)',
                       '2_logistic_test_boundary.png')

# --- Decision Boundary: Linear Regression (Train) ---
plot_decision_boundary(X_train_scaled, y_train, lin_reg,
                       'Linear Regression — Decision Boundary (Train)',
                       '3_linear_train_boundary.png',
                       is_linear=True)

# --- Decision Boundary: Linear Regression (Test) ---
plot_decision_boundary(X_test_scaled, y_test, lin_reg,
                       'Linear Regression — Decision Boundary (Test)',
                       '4_linear_test_boundary.png',
                       is_linear=True)


# --- Karşılaştırma Bar Grafiği ---
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
log_vals = [acc_log, prec_log, rec_log, f1_log]
lin_vals = [acc_lin, prec_lin, rec_lin, f1_lin]

x = np.arange(len(metrics))
width = 0.30

bars1 = ax.bar(x - width/2, log_vals, width, label='Logistic Regression',
               color='#2A9D8F', edgecolor='k', linewidth=0.6)
bars2 = ax.bar(x + width/2, lin_vals, width, label='Linear Regression',
               color='#E76F51', edgecolor='k', linewidth=0.6)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=10)

ax.set_ylabel('Skor', fontsize=12)
ax.set_title('Logistic vs Linear Regression — Metrik Karşılaştırması',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
metric_path = os.path.join(OUTPUT_DIR, '5_metric_comparison.png')
plt.savefig(metric_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  → Kaydedildi: {metric_path}")


# --- Confusion Matrix Karşılaştırma ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, cm, title, cmap in zip(
    axes,
    [cm_log, cm_lin],
    ['Logistic Regression', 'Linear Regression'],
    ['Blues', 'Oranges']
):
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.set_title(f'Confusion Matrix\n{title}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen', fontsize=11)
    ax.set_ylabel('Gerçek', fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['0', '1'])
    ax.set_yticklabels(['0', '1'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, '6_confusion_matrices.png')
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  → Kaydedildi: {cm_path}")


# --- Linear Regression ham çıktı dağılımı ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(y_pred_lin_raw, bins=30, color='#E76F51', edgecolor='k',
        alpha=0.7, label='Linear Reg. Tahmin Değerleri')
ax.axvline(x=0.5, color='red', linestyle='--', linewidth=2,
           label='Threshold = 0.5')
ax.axvline(x=0, color='gray', linestyle=':', linewidth=1.5,
           label='Alt sınır (0)')
ax.axvline(x=1, color='gray', linestyle=':', linewidth=1.5,
           label='Üst sınır (1)')
ax.set_xlabel('Tahmin Değeri', fontsize=12)
ax.set_ylabel('Frekans', fontsize=12)
ax.set_title('Linear Regression — Ham Tahmin Değerleri Dağılımı',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
hist_path = os.path.join(OUTPUT_DIR, '7_linear_raw_predictions.png')
plt.savefig(hist_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  → Kaydedildi: {hist_path}")


print("\n" + "=" * 70)
print("TÜM İŞLEMLER TAMAMLANDI!")
print("=" * 70)
print(f"Görseller '{OUTPUT_DIR}' klasörüne kaydedildi.")
