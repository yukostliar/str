
# 1. 导入必要的库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# 设置可视化风格
sns.set_style("whitegrid")

# 2. 创建目录保存处理后的数据
if not os.path.exists('processed_data'):
    os.makedirs('processed_data')

# 3. 加载数据
df = pd.read_csv('diabetes.csv')
print("原始数据集形状:", df.shape)

# 4. 检查不合理0值
zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("\n=== 检查不合理0值 ===")
zero_counts = df[zero_columns].eq(0).sum()
print(zero_counts)

# 5. 数据清洗：填充不合理0值
df_clean = df.copy()

print("\n=== 开始数据填充 ===")
for column in zero_columns:
    zero_count = (df_clean[column] == 0).sum()
    if zero_count > 0:
        # 计算各组中位数（忽略0值）
        median_non_diabetic = df_clean[(df_clean[column] != 0) & (df_clean['Outcome'] == 0)][column].median()
        median_diabetic = df_clean[(df_clean[column] != 0) & (df_clean['Outcome'] == 1)][column].median()

        # 填充0值
        non_diabetic_mask = (df_clean[column] == 0) & (df_clean['Outcome'] == 0)
        diabetic_mask = (df_clean[column] == 0) & (df_clean['Outcome'] == 1)

        df_clean.loc[non_diabetic_mask, column] = median_non_diabetic
        df_clean.loc[diabetic_mask, column] = median_diabetic

        print(f"{column}: 填充了 {zero_count} 个0值")

# 6. 保存清洗后的完整数据集
df_clean.to_csv('processed_data/diabetes_cleaned.csv', index=False)
print("\n=== 保存清洗后的数据 ===")
print("已保存: processed_data/diabetes_cleaned.csv")

# 7. 分割特征和目标变量
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# 8. 划分训练集和测试集（未缩放）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 9. 将未缩放的数据集保存为CSV
train_data_unscaled = X_train.copy()
train_data_unscaled['Outcome'] = y_train.values

test_data_unscaled = X_test.copy()
test_data_unscaled['Outcome'] = y_test.values

train_data_unscaled.to_csv('processed_data/train_data_unscaled.csv', index=False)
test_data_unscaled.to_csv('processed_data/test_data_unscaled.csv', index=False)

print("\n=== 保存未缩放的数据集 ===")
print("已保存: processed_data/train_data_unscaled.csv")
print("已保存: processed_data/test_data_unscaled.csv")

# 10. 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 11. 将缩放后的数据转回DataFrame
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

# 12. 保存缩放后的数据集
train_data_scaled = X_train_scaled_df.copy()
train_data_scaled['Outcome'] = y_train.values

test_data_scaled = X_test_scaled_df.copy()
test_data_scaled['Outcome'] = y_test.values

train_data_scaled.to_csv('processed_data/train_data_scaled.csv', index=False)
test_data_scaled.to_csv('processed_data/test_data_scaled.csv', index=False)

print("\n=== 保存缩放后的数据集 ===")
print("已保存: processed_data/train_data_scaled.csv")
print("已保存: processed_data/test_data_scaled.csv")

# 13. 保存缩放器（用于后续对新数据的处理）
import joblib

joblib.dump(scaler, 'processed_data/scaler.pkl')
print("已保存: processed_data/scaler.pkl")

# 14. 生成数据报告
print("\n=== 数据预处理报告 ===")
print(f"原始数据形状: {df.shape}")
print(f"清洗后数据形状: {df_clean.shape}")
print(f"训练集形状: {X_train.shape}")
print(f"测试集形状: {X_test.shape}")
print(f"训练集类别分布:\n{y_train.value_counts()}")
print(f"测试集类别分布:\n{y_test.value_counts()}")

# 15. 验证保存的文件
print("\n=== 验证保存的文件 ===")
saved_files = os.listdir('processed_data')
for file in saved_files:
    file_path = os.path.join('processed_data', file)
    if file.endswith('.csv'):
        temp_df = pd.read_csv(file_path)
        print(f"{file}: {temp_df.shape}")

print("\n=== 预处理完成！ ===")
print("现在你可以直接使用处理好的数据进行建模了！")