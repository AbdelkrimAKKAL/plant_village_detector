import io
import numpy as np
from PIL import Image
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, rand, regexp_extract, sha2, udf, when
from pyspark.sql.types import StringType, DoubleType


def sain_ou_malade(dossier):
    if "healthy" in dossier:
        return "sain"
    return "malade"


def taux_vert(contenu):
    img = Image.open(io.BytesIO(contenu)).convert("RGB").resize((64, 64))
    pixels = np.array(img).astype(int)
    r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    return float(((g > r) & (g > b)).mean() * 100)


def taux_marron(contenu):
    img = Image.open(io.BytesIO(contenu)).convert("RGB").resize((64, 64))
    pixels = np.array(img).astype(int)
    r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    return float(((r > g) & (g > b)).mean() * 100)


spark = SparkSession.builder.appName("plant_village").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load("data/sample")

df.printSchema()
print("nombre d'images :", df.count())
df.select("path", "length", "modificationTime").show(5, truncate=False)

df = df.filter(lower(col("path")).rlike("\\.(jpg|jpeg|png)$"))
df = df.filter(col("length") > 1000)
df = df.withColumn("hash", sha2(col("content"), 256))
df = df.dropDuplicates(["hash"])
print("nombre d'images apres nettoyage :", df.count())

df = df.withColumn("dossier", regexp_extract("path", "/([^/]+)/[^/]+$", 1))
df = df.withColumn("label", udf(sain_ou_malade, StringType())(col("dossier")))
df = df.withColumn("taux_vert", udf(taux_vert, DoubleType())(col("content")))
df = df.withColumn("taux_marron", udf(taux_marron, DoubleType())(col("content")))

df = df.select("path", "dossier", "label", "taux_vert", "taux_marron").cache()
df.show(10, truncate=False)
df.groupBy("label").count().show()

# Etape 3 : preparer les variables du modele
df = df.withColumn("label_num", when(col("label") == "sain", 0.0).otherwise(1.0))
assembleur = VectorAssembler(inputCols=["taux_vert", "taux_marron"], outputCol="features")
df_modele = assembleur.transform(df)

# Etape 4 : entrainer et evaluer la regression logistique
entrainement, test = df_modele.randomSplit([0.8, 0.2], seed=42)

effectifs = entrainement.groupBy("label").count().orderBy("label")
print("effectifs d'entrainement avant equilibrage :")
effectifs.show()
nombre = {ligne.label: ligne["count"] for ligne in effectifs.collect()}
if "sain" not in nombre or "malade" not in nombre:
    raise ValueError("Il faut des images saines et malades dans l'entrainement.")

nombre_saines = nombre["sain"]
nombre_malades = nombre["malade"]
a_retirer = max(0, nombre_malades - nombre_saines)
print("nombre de feuilles malades a retirer :", a_retirer)

saines = entrainement.filter(col("label") == "sain")
malades = (
    entrainement.filter(col("label") == "malade")
    .orderBy(rand(seed=42), col("path"))
    .limit(nombre_malades - a_retirer)
)
entrainement_equilibre = saines.unionByName(malades)
print("effectifs d'entrainement apres equilibrage :")
entrainement_equilibre.groupBy("label").count().orderBy("label").show()

regression = LogisticRegression(featuresCol="features", labelCol="label_num")
modele = regression.fit(entrainement_equilibre)
predictions = modele.transform(test).withColumn(
    "prediction_label", when(col("prediction") == 0.0, "sain").otherwise("malade")
)

evaluateur = MulticlassClassificationEvaluator(labelCol="label_num", metricName="accuracy")
print("nombre d'images de test :", predictions.count())
print(f"bonnes predictions sur le test : {evaluateur.evaluate(predictions):.2%}")
predictions.groupBy("label", "prediction_label").count().orderBy("label", "prediction_label").show()
predictions.select("features", "label", "prediction_label", "probability").show(10, truncate=False)

spark.stop()
