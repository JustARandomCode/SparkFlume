#dataset exploration and model training
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline

spark = SparkSession.builder.appName("FraudDetectionTrainer").getOrCreate()
df = spark.read.csv("/home/ubh01/Desktop/spark_material/kafka/cj3syuh6t6/2w6ft6m1by/PS_20174392719_1491204439457_log.csv", header=True, inferSchema=True)

# Index categorical features
type_indexer = StringIndexer(inputCol="type", outputCol="typeIndex")

# Feature assembly
features = ["typeIndex", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
assembler = VectorAssembler(inputCols=features, outputCol="features")

# Classifier
rf = RandomForestClassifier(labelCol="isFraud", featuresCol="features", numTrees=50)

# Pipeline
pipeline = Pipeline(stages=[type_indexer, assembler, rf])
model = pipeline.fit(df)

# Save model
model.write().overwrite().save("fraud_detection_model")


#spark streaming with flume
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.streaming import StreamingContext
from pyspark.streaming.flume import FlumeUtils

spark = SparkSession.builder.appName("FraudDetectionStream").getOrCreate()
sc = spark.sparkContext
ssc = StreamingContext(sc, 10)  # 10-second batch window

# Load trained model
model = PipelineModel.load("fraud_detection_model")

# Connect to Flume stream
flumeStream = FlumeUtils.createStream(ssc, "localhost", 44444)

def process_rdd(rdd):
    if not rdd.isEmpty():
        # Get text data
        raw_lines = rdd.map(lambda x: x[1])
        
        # Convert to DataFrame
        df = spark.read.json(raw_lines)

        # Predict
        predictions = model.transform(df)
        predictions.select("type", "amount", "isFraud", "prediction").filter("prediction = 1.0").show()

flumeStream.foreachRDD(process_rdd)

ssc.start()
ssc.awaitTermination()

#Dummy data
#{"type":"TRANSFER","amount":12000.0,"oldbalanceOrg":20000.0,"newbalanceOrig":8000.0,"oldbalanceDest":0.0,"newbalanceDest":12000.0}




