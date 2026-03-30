from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StringType, StructType

# Initialize SparkSession
spark = SparkSession.builder.appName("KafkaSpamStream").getOrCreate()

# Load pre-trained ML model
model = PipelineModel.load("/home/ubh01/Desktop/flume_kafka_1_1/y6pgxv5zh6j/SMSSpamCollection")  

# Subscribe to Kafka topic
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "spam_topic") \
    .load()

# Extract value as string
messages = df.selectExpr("CAST(value AS STRING) as message")

# Predict using loaded model
predictions = model.transform(messages)

# Display results
query = predictions.select("message", "prediction").writeStream \
    .outputMode("append") \
    .format("console") \
    .start()

query.awaitTermination()

