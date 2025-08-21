# تحلیل و پیش‌بینی قیمت مسکن در کالیفرنیا با استفاده از یادگیری ماشین

## مقدمه

این پروژه بر اساس داده‌های مسکن کالیفرنیا (California Housing Dataset)
انجام شده است. هدف اصلی، تحلیل داده‌ها و ساخت مدل‌هایی برای پیش‌بینی قیمت
خانه‌ها (median_house_value) با استفاده از تکنیک‌های رگرسیون خطی و شبکه‌های
عصبی عمیق است. داده‌ها شامل ویژگی‌هایی مانند موقعیت جغرافیایی، سن خانه،
تعداد اتاق‌ها و درآمد متوسط ساکنان می‌شود.

این نوت‌بوک Jupyter (CaliforniaHousingPrediction.ipynb) مراحل کامل پروژه
را پوشش می‌دهد و برای نمایش مهارت‌هایم در Python، Pandas، Scikit-learn،
Statsmodels و TensorFlow طراحی شده است. پروژه با تمرکز بر پیش‌پردازش
داده‌ها، مهندسی ویژگی و ارزیابی مدل‌ها، نشان‌دهنده رویکرد عملی من به مشکلات
واقعی دنیای داده است.

**مهارت‌های کلیدی به‌کاررفته:**

-   تحلیل اکتشافی داده (EDA)
-   مهندسی ویژگی (Feature Engineering)
-   مدل‌سازی رگرسیون خطی و شبکه عصبی
-   ارزیابی مدل با معیارهایی مانند RMSE و R²

## نیازمندی‌ها

برای اجرای این نوت‌بوک، کتابخانه‌های زیر لازم است:

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    import statsmodels.api as sm
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam

می‌توانید با دستور زیر نصب کنید:

    pip install pandas numpy matplotlib seaborn scikit-learn statsmodels tensorflow

## مراحل پروژه

پروژه به صورت گام‌به‌گام در نوت‌بوک پیاده‌سازی شده است. در ادامه، خلاصه‌ای از
هر مرحله آورده شده:

### 1. بارگذاری و بررسی داده‌ها

-   داده‌ها از فایل `Californiahousing.csv` بارگذاری می‌شوند.
-   بررسی اولیه با `df.head()` و `df.info()` برای شناسایی نال‌ها و انواع
    داده‌ها.
-   حذف سطرهای نال با `df.dropna()` برای اطمینان از کیفیت داده‌ها.
-   نتیجه: داده‌ها شامل ۲۰۴۳۳ ردیف و ۱۰ ستون (۹ عددی و ۱ دسته‌ای) می‌شود.

### 2. مهندسی ویژگی (Feature Engineering)

-   ایجاد ویژگی‌های جدید برای بهبود عملکرد مدل:
    -   `rooms_per_household`: تعداد اتاق‌ها به ازای هر خانوار.
    -   `bedrooms_per_room`: نسبت اتاق‌خواب به کل اتاق‌ها.
    -   `population_per_households`: جمعیت به ازای هر خانوار.
-   این ویژگی‌ها بر اساس تحلیل منطقی داده‌ها اضافه شده‌اند تا روابط پنهان
    را آشکار کنند.

### 3. پیش‌پردازش داده‌ها

-   کدگذاری ویژگی دسته‌ای `ocean_proximity` با One-Hot Encoding
    (`pd.get_dummies`) و حذف اولین دسته برای جلوگیری از
    multicollinearity.
-   جداسازی ویژگی‌ها (X) و هدف (y = median_house_value).
-   تبدیل تمام داده‌ها به نوع float برای سازگاری با مدل‌ها.
-   تقسیم داده‌ها به train/test با نسبت ۷۰/۳۰.
-   مقیاس‌بندی ویژگی‌ها با `StandardScaler` برای بهبود عملکرد مدل‌های مبتنی
    بر گرادیان.

### 4. مدل رگرسیون خطی

-   استفاده از Statsmodels برای مدل OLS (Ordinary Least Squares) و نمایش
    خلاصه آماری (coefficients, p-values, R²).
    -   R²: حدود ۰.۶۵۴ (۶۵.۴% واریانس توضیح داده شده).
    -   ویژگی‌های مهم: median_income (بالاترین ضریب مثبت)،
        bedrooms_per_room.
-   استفاده از Scikit-learn برای LinearRegression و ارزیابی با MSE, RMSE
    و R².
    -   RMSE آموزش: حدود ۷۰۶۳۷.۶۸۹
    -   R² آموزش: ۰.۶۴

### 5. مدل شبکه عصبی عمیق با TensorFlow

-   ساخت مدل Sequential با لایه‌های Dense و Dropout برای جلوگیری از
    overfitting.
    -   لایه ورودی: ۱۵ نورون (تعداد ویژگی‌ها).
    -   لایه‌های پنهان: ۱۲۸، ۶۴ نورون با فعال‌سازی ReLU.
    -   لایه خروجی: ۱ نورون برای پیش‌بینی قیمت.
-   کامپایل با optimizer Adam و loss MSE.
-   آموزش مدل با ۲۰۰ epoch و batch size ۳۲، همراه با early stopping.
-   ارزیابی:
    -   RMSE آموزش: حدود ۶۲۳۰۰
    -   R² آموزش: ۰.۷۰۵
    -   RMSE تست: حدود ۶۳۷۰۰
    -   R² تست: ۰.۶۹۲

### 6. نتیجه گیری

-   شبکه عصبی عملکرد بهتری نسب بت به رگرسیون خطی دارد (R2 بالاتر و RMS
    پایین‌تر )
