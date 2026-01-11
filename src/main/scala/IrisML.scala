import org.apache.spark.ml.classification.DecisionTreeClassifier
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{IndexToString, StringIndexer, VectorAssembler, VectorIndexer}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.ml.Pipeline
import org.apache.spark.sql.types.{DoubleType, StringType, StructField, StructType}

object IrisML {
  val pathToIris = "data/iris.csv"
  val pathToModel = "model/iris_decision_tree_model"

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("IrisDecisionTree")
      .master("local[*]")
      .getOrCreate()

    def loadData(spark: SparkSession, path: String): DataFrame = {
      val schema = StructType(Array(
        StructField("sepal_length", DoubleType, nullable = true),
        StructField("sepal_width", DoubleType, nullable = true),
        StructField("petal_length", DoubleType, nullable = true),
        StructField("petal_width", DoubleType, nullable = true),
        StructField("species", StringType, nullable = true)
      ))

      spark.read
        .option("header", "true")
        .schema(schema)
        .csv(path)
        .na.drop()
    }

    val irisDf = loadData(spark, pathToIris)

    println("Исходные данные ирисов:")
    irisDf.show(5, truncate = false)
    println(s"Всего записей: ${irisDf.count()}")

    val featureCols = Array("sepal_length", "sepal_width", "petal_length", "petal_width")
    val assembler = new VectorAssembler()
      .setInputCols(featureCols)
      .setOutputCol("features")

    val assembledData = assembler.transform(irisDf)

    println("\nДанные после векторизации признаков:")
    assembledData.select("features", "species").show(5, truncate = false)

    val speciesIndexer = new StringIndexer()
      .setInputCol("species")
      .setOutputCol("indexedSpecies")
      .fit(assembledData)

    val featureIndexer = new VectorIndexer()
      .setInputCol("features")
      .setOutputCol("indexedFeatures")
      .setMaxCategories(4)
      .fit(assembledData)

    val Array(trainingData, testData) = assembledData.randomSplit(Array(0.7, 0.3), seed = 42L)

    println(s"\nРазделение данных:")
    println(s"Тренировочная выборка: ${trainingData.count()} записей")
    println(s"Тестовая выборка: ${testData.count()} записей")

    val dt = new DecisionTreeClassifier()
      .setLabelCol("indexedSpecies")
      .setFeaturesCol("indexedFeatures")

    val speciesConverter = new IndexToString()
      .setInputCol("prediction")
      .setOutputCol("predictedSpecies")
      .setLabels(speciesIndexer.labelsArray(0))

    val pipeline = new Pipeline()
      .setStages(Array(speciesIndexer, featureIndexer, dt, speciesConverter))

    val model = pipeline.fit(trainingData)

    val predictions = model.transform(testData)

    predictions.select("predictedSpecies", "species", "features").show(5)

    val evaluator = new MulticlassClassificationEvaluator()
      .setLabelCol("indexedSpecies")
      .setPredictionCol("prediction")
      .setMetricName("accuracy")
    val accuracy = evaluator.evaluate(predictions)

    println(f"Accuracy (Точность):          $accuracy%.4f")

    model.write.overwrite().save(pathToModel)
  }
}
