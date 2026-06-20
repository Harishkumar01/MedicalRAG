import oracledb
import os

username = "rag_dev"
password = "StrongPassword123!" 
dsn = "127.0.0.1:1521/FREEPDB1" 
connection = None
try:
    print(f"Attempting to connect to Oracle DB at {dsn}...")
    # Establish the connection
    connection = oracledb.connect(user=username, password=password, dsn=dsn)
    print("Successfully connected to Oracle Database!")

    # You can now perform database operations, for example, execute a query
    cursor = connection.cursor()
    cursor.execute("SELECT SYSDATE FROM DUAL")
    sysdate = cursor.fetchone()
    print(f"Current database date: {sysdate[0]}")

except oracledb.Error as error:
    print("Error connecting to Oracle Database:")
    print(error)

finally:
    # Close the connection if it was opened
    if connection:
        connection.close()
        print("Oracle Database connection closed.")
