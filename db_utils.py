# db_utils.py
import mysql.connector
import pandas as pd
from db_config import DB_CONFIG


def get_db_connection():
    """获取数据库连接"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Exception as e:
        print(f"数据库连接失败: {e}")
        return None


def read_diabetes_data():
    """从world数据库的diabetes表读取数据"""
    connection = get_db_connection()
    if connection:
        try:
            query = "SELECT * FROM diabetes"  # 读取diabetes表的所有数据
            df = pd.read_sql(query, connection)
            print(f"从数据库读取到 {len(df)} 条糖尿病数据")
            return df
        except Exception as e:
            print(f"读取数据失败: {e}")
            return None
        finally:
            connection.close()


def save_processed_data(processed_df, table_name="diabetes_processed"):
    """将处理后的数据保存到数据库"""
    connection = get_db_connection()
    if connection:
        try:
            cursor = connection.cursor()

            # 创建预处理数据表（如果不存在）
            create_table_query = f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INT AUTO_INCREMENT PRIMARY KEY,
                pregnancies FLOAT,
                glucose FLOAT,
                blood_pressure FLOAT,
                skin_thickness FLOAT,
                insulin FLOAT,
                bmi FLOAT,
                diabetes_pedigree FLOAT,
                age FLOAT,
                outcome INT,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            cursor.execute(create_table_query)

            # 清空现有数据（避免重复）
            cursor.execute(f"DELETE FROM {table_name}")

            # 插入处理后的数据
            insert_query = f"""
            INSERT INTO {table_name} 
            (pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age, outcome)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """

            # 将DataFrame转换为列表格式插入
            data_tuples = [tuple(row) for row in processed_df.to_numpy()]
            cursor.executemany(insert_query, data_tuples)
            connection.commit()

            print(f"成功保存 {cursor.rowcount} 条预处理数据到 {table_name} 表")

        except Exception as e:
            print(f"保存数据失败: {e}")
        finally:
            connection.close()