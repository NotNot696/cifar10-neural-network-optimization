# 🚀 پروژه بهینه‌سازی شبکه عصبی روی دیتاست CIFAR-10

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange.svg)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 درباره پروژه

این پروژه شامل پیاده‌سازی، آموزش و بهینه‌سازی یک شبکه عصبی عمیق (Deep Neural Network) روی دیتاست **CIFAR-10** است.  
هدف اصلی، پیدا کردن بهترین هایپرپارامترها با استفاده از **Keras Tuner** و مقایسه معماری‌های مختلف است.

---

## 🎯 ویژگی‌های کلیدی

- ✅ بارگذاری و پیش‌پردازش دیتاست CIFAR-10
- ✅ تقسیم داده به **Train / Validation / Test** با نسبت ۶۸٪، ۱۷٪ و ۱۵٪
- ✅ پیاده‌سازی دو معماری:
  - **Deep Neural Network** (۵ لایه مخفی)
  - **Wide & Deep Neural Network**
- ✅ بهینه‌سازی هایپرپارامترها با **Keras Tuner (RandomSearch)**
- ✅ استفاده از **Callback‌های پیشرفته**:
  - `EarlyStopping` – جلوگیری از Overfitting
  - `ModelCheckpoint` – ذخیره بهترین مدل
  - `ReduceLROnPlateau` – کاهش خودکار نرخ یادگیری
- ✅ ارزیابی با معیارهای **Accuracy، F1-Score، ROC-AUC**
- ✅ ذخیره نتایج و نمودارها به‌صورت خودکار

---

## 🧠 معماری شبکه

### ۱. مدل Deep (بهینه‌شده)

| لایه | نوع | تعداد نورون | فعال‌سازی |
|------|------|-------------|-----------|
| ۱ | Flatten | – | – |
| ۲ | Dense | ۵۱۲ | ReLU |
| ۳ | BatchNormalization | – | – |
| ۴ | Dropout | ۰.۲ | – |
| ۵ | Dense | ۲۵۶ | ReLU |
| ۶ | BatchNormalization | – | – |
| ۷ | Dropout | ۰.۲ | – |
| ۸ | Dense | ۱۲۸ | ReLU |
| ۹ | BatchNormalization | – | – |
| ۱۰ | Dropout | ۰.۲ | – |
| ۱۱ | Dense | ۶۴ | ReLU |
| ۱۲ | Dropout | ۰.۲ | – |
| ۱۳ | Dense | ۱۰ | Softmax |

**تعداد پارامترها:** ~۱.۷۵ میلیون

---

### ۲. مدل Wide & Deep

- **مسیر Wide:** ۱ لایه با ۱۰۲۴ نورون
- **مسیر Deep:** ۳ لایه با ۵۱۲، ۲۵۶ و ۱۲۸ نورون
- **ترکیب:** Concatenate
- **خروجی:** Dense(10, Softmax)

**تعداد پارامترها:** ~۴.۹ میلیون

---

## 📊 نتایج نهایی (مدل Deep بهینه‌شده)

| مجموعه داده | دقت (Accuracy) | F1-Score | ROC-AUC |
|-------------|----------------|----------|---------|
| **Train**    | **۵۹.۲۷٪**     | ۰.۵۸۹۱  | ۰.۹۲۱۸ |
| **Validation** | ۵۳.۴۹٪       | ۰.۵۲۹۸  | ۰.۸۹۸۳ |
| **Test**     | **۵۳.۶۶٪**     | ۰.۵۳۱۶  | ۰.۸۹۶۲ |

### بهترین هایپرپارامترهای پیدا شده

| هایپرپارامتر | مقدار بهینه |
|--------------|-------------|
| نرخ یادگیری | ۰.۰۰۱۱۹ |
| تعداد لایه‌ها | ۲ |
| نورون‌های لایه ۱ | ۳۲۰ |
| Dropout لایه ۱ | ۰.۲ |
| نورون‌های لایه ۲ | ۳۲۰ |
| Dropout لایه ۲ | ۰.۲ |

### نمودار کاهش خطا

![Loss Plot](images/loss_plot.png)

---

## 📁 ساختار پروژه

```
cifar10-neural-network-optimization/
│
├── main.py                     # نقطه ورود اصلی
├── requirements.txt            # کتابخانه‌های مورد نیاز
├── README.md                   # مستندات پروژه
├── .gitignore                  # فایل‌های نادیده در گیت
│
├── src/                        # کدهای ماژولار
│   ├── data_loader.py          # بارگذاری و پیش‌پردازش داده
│   ├── model_builder.py        # ساخت مدل‌های Deep و Wide & Deep
│   ├── tuner.py                # تنظیمات Keras Tuner
│   ├── train.py                # آموزش مدل نهایی
│   └── evaluate.py             # ارزیابی و محاسبه معیارها
│
├── notebooks/                  # نوت‌بوک اصلی
│   └── cifar10_optimization.ipynb
│
├── outputs/                    # نتایج ذخیره‌شده
│   ├── best_hyperparameters.txt
│   └── evaluation_results.csv
│
└── images/                     # نمودارها
    └── loss_plot.png
```

---

## 🛠️ نصب و اجرا

### ۱. کلون کردن مخزن

```bash
git clone https://github.com/NotNot696/cifar10-optimization.git
cd cifar10-optimization
```

### ۲. نصب کتابخانه‌ها

```bash
pip install -r requirements.txt
```

### ۳. اجرای پروژه

```bash
python main.py
```

### ۴. اجرای نوت‌بوک

فایل `notebooks/cifar10_optimization.ipynb` را در Jupyter یا Google Colab باز کنید و سلول‌ها را به‌ترتیب اجرا کنید.

---

## 📦 کتابخانه‌های استفاده‌شده

| کتابخانه | نسخه | کاربرد |
|----------|------|--------|
| `tensorflow` | ≥ ۲.۰ | ساخت و آموزش مدل |
| `keras-tuner` | ≥ ۱.۰ | بهینه‌سازی هایپرپارامترها |
| `scikit-learn` | ≥ ۰.۲۴ | تقسیم داده و معیارهای ارزیابی |
| `matplotlib` | ≥ ۳.۰ | رسم نمودارها |
| `pandas` | ≥ ۱.۰ | ذخیره و نمایش جدول نتایج |
| `numpy` | ≥ ۱.۱۹ | عملیات عددی |

---

## 🧠 دستاوردهای پروژه

- درک کامل از **پیش‌پردازش داده** در دیتاست‌های تصویری
- آشنایی با **Keras Tuner** و بهینه‌سازی خودکار هایپرپارامترها
- پیاده‌سازی **Callbackهای پیشرفته** برای آموزش هوشمندانه
- مقایسه عملی دو معماری **Deep** و **Wide & Deep**
- استفاده از **معیارهای متنوع ارزیابی** (Accuracy, F1, AUC)
- طراحی یک پروژه **ماژولار و قابل توسعه** با ساختار حرفه‌ای

---

## 🔍 تحلیل نتایج

- **دقت نهایی ۵۳.۶۶٪** – برای یک شبکه کاملاً متصل روی CIFAR-10 قابل قبول است.
- **ROC-AUC بالای ۰.۸۹** – نشان‌دهنده قدرت تشخیص خوب مدل است.
- **عدم Overfitting** – اختلاف کم بین Validation و Test.
- **توقف به‌موقع** – Early Stopping در Epoch ۲۵ جلوی آموزش اضافی را گرفت.

---

## 📄 مجوز

این پروژه تحت مجوز **MIT** منتشر شده است.

---

## 👨‍💻 توسعه‌دهنده

**امیر ارسلان فرهمند**  
GitHub: [@NotNot696](https://github.com/NotNot696)

---