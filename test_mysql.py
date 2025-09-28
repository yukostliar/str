# import mysql.connector
# # 创建数据库连接
# db = mysql.connector.connect(
#    host="127.0.0.1", # 数据库主机地址
#    user="root", # 用户名
#    password="030830", # 密码
#    database="world" # 数据库名称
#
#
# )
# print("数据库连接成功！")
# db.close()

import mysql.connector
import pandas as pd
import matplotlib.pyplot as plt

# 连接到 MySQL 数据库
mydb = mysql.connector.connect(
    host="127.0.0.1",
    r="root",
    password="030830",
    database="world"
)

# 创建游标对象
mycursor = mydb.cursor()

# 执行查询以获取不同年龄区间的总人数和糖尿病患者人数
query = """
SELECT 
    FLOOR(age / 10) * 10 AS age_range_start,
    FLOOR(age / 10) * 10 + 9 AS age_range_end,
    COUNT(*) AS total_count,
    SUM(CASE WHEN Outcome = 1 THEN 1 ELSE 0 END) AS diabetic_count
FROM diabetes
GROUP BY FLOOR(age / 10)
"""
mycursor.execute(query)
results = mycursor.fetchall()

# 将查询结果转换为 DataFrame
df = pd.DataFrame(results, columns=['age_range_start', 'age_range_end', 'total_count', 'diabetic_count'])

# 计算不同年龄区间的糖尿病发病率
df['diabetes_incidence_rate'] = (df['diabetic_count'] / df['total_count'] * 100).round(2)

# 找出糖尿病发病率最高的年龄段
max_incidence_row = df[df['diabetes_incidence_rate'] == df['diabetes_incidence_rate'].max()]

print("糖尿病发病率最高的年龄段:")
print(max_incidence_row[['age_range_start', 'age_range_end', 'diabetes_incidence_rate']])

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置 matplotlib 的字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# 绘制不同年龄区间糖尿病发病率的柱状图
plt.bar(df['age_range_start'].astype(str) + '-' + df['age_range_end'].astype(str), df['diabetes_incidence_rate'])
plt.xlabel('年龄区间')
plt.ylabel('糖尿病发病率 (%)')
plt.title('不同年龄区间的糖尿病发病率')
plt.xticks(rotation=45)
plt.show()

# 关闭游标和数据库连接
mycursor.close()
mydb.close()