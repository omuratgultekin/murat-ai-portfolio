[English](README.md) | **Türkçe**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omuratgultekin/murat-ai-portfolio/blob/main/projects/heart-disease-nn/heart_disease_analysis.ipynb)

# Kalp Hastalığı Sınıflandırması: Sıfırdan Yapay Sinir Ağı

**Bağlam:** Walsh College Yapay Zeka ve Makine Öğrenmesi Doktora (DBA) programı vaka çalışması.

UCI Cleveland Kalp Hastalığı veri seti (303 hasta kaydı, 13 klinik özellik) üzerinde ikili sınıflandırma; klasik makine öğrenmesi veri mühendisliği ile derin öğrenmenin matematiksel temelleri arasında köprü kurarak, vektörize edilmiş bir NumPy çok katmanlı algılayıcısının (`NeuralNetworkScratch`) sıfırdan yazılmasını ve TensorFlow/Keras ile birebir matematiksel denkliğinin doğrulanmasını içerir.

---

## 1. Veri Hazırlama ve Ölçeklendirme (Feature Scaling)

Yapay sinir ağları, girdi özelliklerinin sayısal ölçeklerine karşı son derece hassastır.

- **Ölçek dengesizliği problemi:** Veri setinde serum kolesterol (`chol`) değeri ortalama ~250 mg/dl civarındayken, egzersize bağlı ST çökmesi (`oldpeak`) ~1.5 civarındadır. Ölçeklendirme yapılmazsa gradyan güncellemeleri büyük ölçekli özelliklere aşırı ağırlık verir ve optimizasyon kararsızlaşır.
- **Standartlaştırma (`StandardScaler`):** Tüm özellikler ortalaması $0$ ve standart sapması $1$ olacak şekilde aynı sayısal düzleme çekilir:

$$
X_{\text{std}} = \frac{X - \mu}{\sigma}
$$

- **Veri sızıntısı (Data Leakage) önlemi:** Veri seti tabakalı (stratified) olarak %70 eğitim, %15 doğrulama ve %15 test olacak şekilde bölünür. `StandardScaler` **yalnızca eğitim seti** üzerinde öğrenilir (`fit_transform`); doğrulama ve test setleri eğitimden öğrenilen $\mu$ ve $\sigma$ parametreleriyle dönüştürülür (`transform`). Test seti `fit` aşamasına dahil edilseydi, test verisinin istatistiksel bilgisi eğitime sızmış olurdu.
- **Eksik veriler (`?`):** `ca` (4 eksik) ve `thal` (2 eksik) sütunlarındaki `?` değerleri, 303 satırlık küçük veri setini daraltmamak için satır silmek yerine mod (en sık değer) atamasıyla doldurulmuştur.
- **Aykırı değerler neden silinmedi?** Standart veri temizliğinde istatistiksel aykırı değerler genelde çıkarılır. Ancak klinik tıp verilerinde çok yüksek tansiyon (`trestbps > 170` mm Hg) veya yüksek kolesterol değerleri ölçüm hatası değil, hastalığın en kritik belirtileridir; bu vakaları silmek modeli yüksek riskli hastalara karşı kör etmek anlamına gelir.

---

## 2. Sıfırdan Sinir Ağı Matematiği (`NeuralNetworkScratch`)

Yazılan `NeuralNetworkScratch` sınıfı, girdiyi ileri yayılımla olasılığa dönüştürür ve zincir kuralını kullanarak hatayı geriye doğru dağıtıp ağırlıkları günceller.

```mermaid
flowchart LR
    X["Girdi (X)"] --> Z1["Gizli Katman: Z1 = X*W1 + b1"]
    Z1 --> A1["Sigmoid: A1 = sigmoid(Z1)"]
    A1 --> Z2["Cikti Katmani: Z2 = A1*W2 + b2"]
    Z2 --> A2["Sigmoid: A2 = sigmoid(Z2)"]
    A2 --> L["BCE Kayip (L)"]
    L -.->|"dZ2 = A2 - Y"| Z2
    Z2 -.->|"dW2, db2"| A1
    A1 -.->|"dZ1 = (dZ2*W2^T) * A1*(1 - A1)"| Z1
    Z1 -.->|"dW1, db1"| X
```

### İleri Yayılım (Forward Propagation)

Her katmanda matris çarpımı uygulanır ve doğrusal olmayan Sigmoid aktivasyonundan geçirilir:

$$
Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}, \qquad A^{[l]} = \sigma(Z^{[l]}) = \frac{1}{1 + e^{-Z^{[l]}}}
$$

### İkili Çapraz Entropi Kaybı (Binary Cross-Entropy Loss)

Modelin tahmin ettiği olasılık $a_2 = A^{[2]}$ ile gerçek etiket $y \in \{0, 1\}$ arasındaki sapmayı $m$ örnek üzerinden ölçer:

$$
L = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(a_2^{(i)}) + \left(1 - y^{(i)}\right) \log\left(1 - a_2^{(i)}\right) \right]
$$

### Geri Yayılım (Backpropagation) ve Zincir Kuralı Sadeleşmesi

İkili çapraz entropi kaybı ile Sigmoid çıktı katmanı birlikte kullanıldığında matematiksel olarak son derece temiz bir sadeleşme ortaya çıkar:

- Kayıp fonksiyonunun ($L$) tahmine ($a_2$) göre türevi:

$$
\frac{\partial L}{\partial a_2} = \frac{a_2 - y}{a_2(1 - a_2)}
$$

- Sigmoid fonksiyonunun türevi:

$$
\sigma'(z_2) = a_2(1 - a_2)
$$

- Zincir kuralı gereği bu iki ifade çarpıldığında pay ve payda birbirini götürür:

$$
dZ^{[2]} = \frac{\partial L}{\partial Z^{[2]}} = \frac{\partial L}{\partial a_2} \cdot \sigma'(Z^{[2]}) = A^{[2]} - Y
$$

Yani çıktı katmanındaki hata sinyali doğrudan **"tahmin edilen olasılık − gerçek değer"** ($A^{[2]} - Y$) farkına indirgenir ve bu sinyal gizli katmana geri yayılır ($\odot$ eleman bazlı çarpımı gösterir):

$$
dW^{[2]} = \frac{1}{m} A^{[1]T} \cdot dZ^{[2]}, \qquad db^{[2]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[2]}_{i}
$$

$$
dZ^{[1]} = \left(dZ^{[2]} \cdot W^{[2]T}\right) \odot A^{[1]} \odot \left(1 - A^{[1]}\right)
$$

$$
dW^{[1]} = \frac{1}{m} X^T \cdot dZ^{[1]}, \qquad db^{[1]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[1]}_{i}
$$

---

## 3. Matematiksel Denklik Testi ve Keras Karşılaştırması

Sıfırdan yazılan modelin matematiksel doğruluğunu optimizasyon rastlantısallığından bağımsız kanıtlamak için `NeuralNetworkScratch` (`[13, 16, 1]`) ağırlıkları ve bias değerleri birebir aynı mimarideki `tf.keras.Sequential` katmanlarına (`set_weights`) kopyalandı. Aynı eğitim verisi üzerinde:

- **Maksimum mutlak olasılık farkı:** `8.93e-08`
- **Mutlak BCE kayıp farkı:** `2.15e-08`
- **Denklik doğrulaması:** `atol < 1e-6` sınırında başarılı

![Scratch ve Keras Kayıp Eğrileri](assets/scratch_vs_keras_loss.png)

### Aktivasyon Fonksiyonları ve Optimizasyon Algoritmaları

- **Sigmoid vs. ReLU:** Sigmoid türevi en fazla $0.25$ değerini alabildiği için derin katmanlarda geriye doğru gidildikçe gradyan üstel biçimde küçülür (*vanishing gradients*). $\text{ReLU}(z) = \max(0, z)$ ise pozitif girdiler için türevini sabit $1$ olarak korur ve gradyan akışını sürdürür.
- **SGD vs. Adam:** SGD sabit öğrenme oranı $\alpha$ ile ilerlediği için dar kayıp vadilerinde yavaş kalır. Adam, gradyanların birinci momentini (momentum) ve ikinci momentini (parametre bazlı uyarlanabilir adım ölçeği) takip ederek düz bölgelerde hızlanır, dik eğimlerde adımı küçültür.

> [!NOTE]
> **Teori vs. Küçük Veri Gerçeği:** ReLU + Adam derin ağlarda gradyan sönümlemesini çözüp çok hızlı yakınsasa da, 303 satırlık bu küçük klinik veri setinde (`%70` eğitim bölümü, 300 epoch) `Sigmoid + Adam` (`ROC AUC 0.9067`, `F1 0.8333`), `ReLU + Adam`'dan (`ROC AUC 0.5981`, `F1 0.3077`) belirgin biçimde daha iyi genelleme göstermiştir. Küçük örneklemlerde düzenlileştirilmemiş ReLU + Adam kurulumları erken epoch'larda aşırı öğrenmeye veya nöron sönmesine gidebilirken, sınırlı çıkış aralığına sahip Sigmoid birimleri doğal bir düzenlileştirme (regularization) etkisi sağlamıştır.

---

## 4. Ölçülen Deney Sonuçları

### Scratch MLP vs. Klasik Doğrusal Baseline (Test Seti)

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| NumPy Scratch MLP (`[13, 16, 1]`, Sigmoid, LR `0.1`, 600 epoch) | 0.8696 | 0.8261 | 0.9048 | 0.8636 | 0.9333 |
| Logistic Regression (L2) | 0.8478 | 0.7917 | 0.9048 | 0.8444 | 0.9390 |

303 satırlık tabular veride düzenli doğrusal `LogisticRegression` aynı duyarlılığı (`Recall 0.9048`) yakalayıp sıralama ayrımında (`ROC AUC 0.9390` vs `0.9333`) öne geçmektedir; bu sonuç, küçük tablolu veride ham doğruluk için derin mimarinin zorunlu olmadığını, bu çalışmadaki MLP'nin asıl değerinin derin öğrenme mekaniklerini ilk ilkelerden doğrulamak olduğunu gösterir.

### Aktivasyon ve Optimizasyon Karşılaştırması (Keras, 300 epoch)

| Konfigürasyon | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| Sigmoid + SGD (`lr=0.1`) | 0.8261 | 0.8261 | 0.9219 |
| Sigmoid + Adam (`lr=0.005`) | 0.8261 | 0.8333 | 0.9067 |
| ReLU + SGD (`lr=0.1`) | 0.8043 | 0.8000 | 0.8705 |
| ReLU + Adam (`lr=0.005`) | 0.6087 | 0.3077 | 0.5981 |

### Öğrenme Oranı Taraması (NumPy `[13, 16, 1]`, 500 epoch)

| Öğrenme oranı (LR) | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| 0.001 | 0.8043 | 0.7273 | 0.9314 |
| 0.010 | 0.8696 | 0.8571 | 0.9619 |
| 0.100 | 0.8478 | 0.8444 | 0.9352 |
| 0.500 | 0.8261 | 0.8261 | 0.9181 |

![Öğrenme Oranı Taraması](assets/learning_rate_sweep.png)

### Ağ Mimarisi Taraması (NumPy, `lr=0.1`, 600 epoch)

| Gizli katmanlar | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| `[8]` | 0.8696 | 0.8636 | 0.9314 |
| `[16]` | 0.8696 | 0.8636 | 0.9333 |
| `[32]` | 0.8478 | 0.8444 | 0.9314 |
| `[16, 8]` | 0.8696 | 0.8636 | 0.9257 |
| `[32, 16]` | 0.8478 | 0.8444 | 0.9295 |

### Sınırlar (Limitations)

303 kayıttan ayrılan %15'lik test kümesi yalnızca **46 hastadan** oluşmaktadır; tek bir hastanın tahmininin değişmesi test doğruluğunu $\pm 2.17$ puan oynatır. Klinik düzeyde güvenilir karşılaştırma için tek bir sabit bölme yerine 5 katlı tabakalı çapraz doğrulama (5-fold stratified CV) gerekir.

---

## 5. Karşılaşılan Hatalardan Çıkarılan Mühendislik Dersleri

### A. Sayısal Hassasiyet Farkı (`float64` vs. `float32`)

NumPy hesaplamaları varsayılan olarak 64-bit (`float64`) hassasiyette yaparken, TensorFlow/Keras bellek verimliliği ve GPU hızlandırması için 32-bit (`float32`) kullanır. Ağırlıklar birebir kopyalandığında oluşan `8.93e-08` (TF 2.20'de `1.27e-07`) farkı matematiksel bir bug değil, donanımsal bit hassasiyeti farkıdır; bu nedenle çerçeveler arası doğrulama toleransı `1e-7` yerine `1e-6` olmalıdır.

### B. Notebook Mühendisliği ve Hücre Bağımsızlığı (Colab-Proof Tasarım)

1. **Çift kaynaklı veri yükleme:** Yalnızca yerel `heart.csv` yoluna güvenmek Google Colab gibi temiz ortamlarda `FileNotFoundError` üretir. `try / except FileNotFoundError` ile resmi UCI Cleveland URL'sine otomatik geri dönüş eklemek sıfır kurulumla çalışmayı garantiler.
2. **Savunmacı hücre kapsamı:** Şablon notebook'larda hücreler sırasız çalıştırıldığında önceki hücrede üretilen `X_train_scaled` gibi ara değişkenlerin bulunmaması `NameError` doğurabilir. Ölçeklendirmeyi (`StandardScaler`, yalnızca `X_train` üzerinde `fit_transform`) tüketen eğitim hücresi içinde kapsüllemek veya korumalı kontrol eklemek, veri sızıntısını önlerken hücre bağımsızlığı sağlar.

---

## 6. Adalet (Fairness) ve Klinik Risk

Cleveland veri setinde belirgin bir cinsiyet dengesizliği vardır: **206 erkek (%68)** ve **97 kadın (%32)**. Erkek ağırlıklı bir örneklem üzerinden hesaplanan genel mod ataması ve küresel ölçeklendirme, kadın hastalara özgü fizyolojik referansları ve semptom örüntülerini maskeleyebilir.

### Ampirik Cinsiyet Alt Grubu Denetimi (`NeuralNetworkScratch`, Test Seti)

| Alt Grup | Eşik (Threshold) | N | Pozitif | Accuracy | Precision | Recall | F1-Score | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Erkek (`sex=1`) | 0.50 | 34 | 17 | 0.8529 | 0.8000 | 0.9412 | 0.8649 | 1 |
| Kadın (`sex=0`) | 0.50 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |
| Kadın (`sex=0`) | 0.40 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |
| Kadın (`sex=0`) | 0.35 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |

Kadın alt grubunda toplam doğruluk (`0.9167`) erkek grubundan (`0.8529`) yüksek görünse de kadın duyarlılığı daha düşüktür (`Recall 0.7500` vs `0.9412`) ve kadın karar eşiğini `0.35` seviyesine çekmek kaçırılan vakayı geri kazanmamıştır. Bu bulgu, erkek ağırlıklı özellik temsilinden doğan düşük olasılıklı yanlış negatiflerin tek başına sonradan eşik ayarlamasıyla çözülemeyeceğini ve 12 kadın test hastası (yalnızca 4 pozitif) üzerinde güvenilir eşik kalibrasyonu için dengeli veri veya çapraz doğrulama gerektiğini göstermektedir.

---

## 7. Notebook'u Çalıştırma

Doğrudan [Google Colab](https://colab.research.google.com/github/omuratgultekin/murat-ai-portfolio/blob/main/projects/heart-disease-nn/heart_disease_analysis.ipynb) üzerinden açabilir veya yerelde [heart_disease_analysis.ipynb](heart_disease_analysis.ipynb) dosyasını çalıştırabilirsiniz:

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_analysis.ipynb
```

---

## 8. Veri Seti ve Atıf

- **Dahil edilen dosya:** Çevrimdışı tekrarlanabilirlik için işlenmiş Cleveland alt kümesi ([heart.csv](heart.csv) — 303 satır, 14 sütun) repoya dahil edilmiştir; dosya yoksa notebook resmi UCI bağlantısından otomatik indirir.
- **Kaynak:** [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Lisans:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Atıf:** Jánosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
