import pandas as pd

print("جاري سحب البيانات...")
# رابط بديل ومباشر لنفس مجموعة البيانات
url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
df = pd.read_csv(url)

# توحيد أسماء الأعمدة لتتطابق مع الكود الخاص بالتدريب
df.rename(columns={
    'trestbps': 'trtbps',
    'exang': 'exng',
    'slope': 'slp',
    'ca': 'caa',
    'thal': 'thall',
    'target': 'output'
}, inplace=True)

# حفظ الملف في مجلد المشروع
df.to_csv("heart.csv", index=False)
print("تم إنشاء ملف heart.csv بنجاح!")