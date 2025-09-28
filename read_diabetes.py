# read_diabetes.py
import mysql.connector
import pandas as pd
from db_config import DB_CONFIG


def read_diabetes_table():
    """读取world数据库中的diabetes表"""
    try:
        # 连接数据库
        connection = mysql.connector.connect(**DB_CONFIG)
        print("数据库连接成功")

        # 读取diabetes表的所有数据
        query = "SELECT * FROM diabetes"
        df = pd.read_sql(query, connection)

        print(f"成功读取diabetes表，共{len(df)}条数据")
        print(f"数据列名: {df.columns.tolist()}")

        # 关闭连接
        connection.close()
        print("数据库连接已关闭")

        return df

    except Exception as e:
        print(f"读取数据失败: {e}")
        return None

# 测试读取
if __name__ == "__main__":
    data = read_diabetes_table()
    if data is not None:
        print("\n数据前5行:")
        print(data.head())
        print(f"\n数据形状: {data.shape}")