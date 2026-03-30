from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import StructType, StructField, StringType

spark = SparkSession.builder \
    .appName("Telecom Log Stream") \
    .getOrCreate()

schema = StructType([
    StructField("timestamp", StringType(), True),
    StructField("component", StringType(), True),
    StructField("log_level", StringType(), True),
    StructField("message", StringType(), True),
])

csv_file_path = "/path/to/your/csv/file.csv"

df = spark.read.csv(csv_file_path, header=True, inferSchema=True)

df.printSchema()
df.show()

logs_df = df.select("timestamp", "component", "log_level", "message")

console_query = logs_df \
    .writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", "false") \
    .start()

hdfs_output_path = "hdfs://localhost:9000/telecom_logs"

hdfs_query = logs_df \
    .writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", hdfs_output_path) \
    .option("checkpointLocation", "/tmp/checkpoint") \
    .start()

console_query.awaitTermination()

