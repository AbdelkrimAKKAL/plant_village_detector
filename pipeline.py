import io
import numpy as np
from PIL import Image
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_extract, sha2, udf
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

df = df.select("path", "dossier", "label", "taux_vert", "taux_marron")
df.show(10, truncate=False)
df.groupBy("label").count().show()

spark.stop()