from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import Tokenizer, StopWordsRemover, CountVectorizer, NGram
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline

def main():
    # Start Spark session
    spark = SparkSession.builder.appName("SMS Word Cloud and Classifier").getOrCreate()

    # Load dataset
    df = spark.read.csv("/home/ubh01/Desktop/sparkMLlib/hwjfk73qi8/SMSSpamCollection.csv", header=True, inferSchema=True)
    df = df.withColumnRenamed("label", "label").withColumnRenamed("message", "text")

    # Tokenization
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    tokenized_df = tokenizer.transform(df)

    # Custom stopwords
    custom_stopwords = StopWordsRemover.loadDefaultStopWords("english") + ["-", "-", "'s", "rt", "via"]

    remover = StopWordsRemover(inputCol="words", outputCol="filtered").setStopWords(custom_stopwords)
    clean_df = remover.transform(tokenized_df)

    # CountVectorizer
    vectorizer = CountVectorizer(inputCol="filtered", outputCol="features")
    vector_model = vectorizer.fit(clean_df)
    vectorized_df = vector_model.transform(clean_df)

    # Split into training and test
    train_data, test_data = vectorized_df.randomSplit([0.8, 0.2], seed=42)

    # Logistic Regression
    lr = LogisticRegression(labelCol="label", featuresCol="features")
    lr_model = lr.fit(train_data)
    lr_predictions = lr_model.transform(test_data)

    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    lr_accuracy = evaluator.evaluate(lr_predictions)
    print("\nLogistic Regression Accuracy: {}".format(lr_accuracy))

    # Random Forest
    rf = RandomForestClassifier(labelCol="label", featuresCol="features")
    rf_model = rf.fit(train_data)
    rf_predictions = rf_model.transform(test_data)
    rf_accuracy = evaluator.evaluate(rf_predictions)
    print("Random Forest Accuracy: {}".format(rf_accuracy))

    # N-Grams (bi-gram and tri-gram just to test output)
    bigram = NGram(n=2, inputCol="filtered", outputCol="bigrams")
    trigram = NGram(n=3, inputCol="filtered", outputCol="trigrams")

    bi_df = bigram.transform(clean_df)
    tri_df = trigram.transform(clean_df)

    print("\nSample Bigrams and Trigrams:")
    bi_df.select("bigrams").show(5, truncate=False)
    tri_df.select("trigrams").show(5, truncate=False)

    # Optional: Build a pipeline
    pipeline = Pipeline(stages=[
        tokenizer,
        remover,
        vectorizer,
        LogisticRegression(labelCol="label", featuresCol="features")
    ])
    pipeline_model = pipeline.fit(train_data)
    pipeline_predictions = pipeline_model.transform(test_data)
    pipeline_accuracy = evaluator.evaluate(pipeline_predictions)
    print("Pipeline Accuracy (LogReg): {}".format(pipeline_accuracy))

    spark.stop()

if __name__ == "__main__":
    main()




