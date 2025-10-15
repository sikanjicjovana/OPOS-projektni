from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
    BooleanType
)
from pyspark.sql import functions as F

def analyse_collaborations(df):
    df = (
        df.filter(
            F.col("popularity").isNotNull()
            & F.col("artists").isNotNull()
        ) 
        .withColumn("popularity", F.col("popularity").cast("double")) 
        .select("track_id", "artists", "popularity")
    )
    
    solo_tracks = (
        df.withColumn("artist_list", F.split(F.col("artists"), ";"))
            .filter(F.size(F.col("artist_list")) == 1)
            .withColumn("artist", F.col("artist_list")[0])
    )
    
    solo_popularity = (
        #df.withColumn("artist", F.explode(F.split(F.col("artists"), ";")))
        solo_tracks.groupBy("artist")
                    .agg(F.round(F.avg("popularity"), 2).alias("average_solo_popularity"))
    )
    
    collaborations = (
        df.withColumn("artist_list", F.split(F.col("artists"), ";"))
            .filter(F.size(F.col("artist_list")) > 1)
            .select("track_id", "artist_list", "popularity")
    )
     
    collab_popularity = (
        collaborations.withColumn("artist", F.explode(F.col("artist_list")))
                        .join(solo_popularity, on="artist", how="left")
                        .groupBy("track_id")
                        .agg(
                            F.collect_set("artist").alias("artists"),
                            F.avg("popularity").alias("average_collab_popularity"),
                            F.min("average_solo_popularity").alias("min_solo_popularity")
                        )
                        .filter(F.col("min_solo_popularity").isNotNull()) #dodala jer sam imala null vrijednosti jer valjda neki nemaju solo pjesme
    )
    
    top_10_collaborations = (
        collab_popularity.groupBy("artists")
                            .agg(
                                F.count("*").alias("collab_count"),
                                F.round(F.avg("average_collab_popularity"), 2).alias("average_collab_popularity"),
                                F.round(F.avg("min_solo_popularity"), 2).alias("average_min_solo_popularity")
                            )
                            .withColumn("difference_in_popularity", F.round(F.col("average_collab_popularity") - F.col("average_min_solo_popularity"), 2))
                            .orderBy(F.col("collab_count").desc())
                            .limit(10)                       
    )  
    return top_10_collaborations

def breakthrough_songs_analysis(df):
    df = (
        df.filter(
            F.col("track_id").isNotNull()
            & F.col("album_name").isNotNull()
            & F.col("track_name").isNotNull()
            & F.col("popularity").isNotNull()
            & F.col("energy").isNotNull()
            & F.col("danceability").isNotNull()
            & F.col("valence").isNotNull()
        ) 
        .withColumn("popularity", F.col("popularity").cast("double")) 
        .select("track_id", "album_name", "track_name", "popularity", "energy", "danceability", "valence")
    )
    
    album_average_popularity = (
        df.groupBy("album_name")
            .agg(F.round(F.avg("popularity"), 2).alias("album_popularity"))
    )
    
    df = df.join(album_average_popularity, on="album_name")
    
    breakthrough = df.filter(
        (F.col("popularity") > 80) & (F.col("album_popularity") < 50)
    ).select("album_name", "track_name", "popularity", "energy", "danceability", "valence")
    
    other_songs = (
        df.join(breakthrough.select("album_name").distinct(), on="album_name")
            .filter(F.col("popularity") <= 80)
    )
    
    comparison = (
        other_songs.groupBy("album_name")
            .agg(
                F.round(F.avg("energy"), 3).alias("avg_energy_others"),
                F.round(F.avg("danceability"), 3).alias("avg_danceability_others"),
                F.round(F.avg("valence"), 3).alias("avg_valence_others")
            )
            .join(breakthrough.groupBy("album_name")
                  .agg(
                        F.round(F.avg("energy"), 3).alias("avg_energy_breakthrough"),
                        F.round(F.avg("danceability"), 3).alias("avg_danceability_breakthrough"),
                        F.round(F.avg("valence"), 3).alias("avg_valence_breakthrough")
                  ), on="album_name")
    )
    
    result = comparison.select(
        "album_name",
        F.round(F.col("avg_energy_breakthrough") - F.col("avg_energy_others"), 2).alias("energy_diff"),
        F.round(F.col("avg_danceability_breakthrough") - F.col("avg_danceability_others"), 2).alias("danceability_diff"),
        F.round(F.col("avg_valence_breakthrough") - F.col("avg_valence_others"), 2).alias("valence_diff"),
    )   
    
    return result

def sweet_spot_tempo_analysis(df):
    df_clean = (
        df.filter(
            F.col("track_genre").isNotNull()
            & F.col("popularity").isNotNull()
            & F.col("tempo").isNotNull()
        )
        .withColumn("popularity", F.col("popularity").cast("double"))
        .select("track_genre", "popularity", "tempo")
    )
    
    top_genres = (
        df_clean.groupBy("track_genre")
                .agg(F.round(F.avg("popularity"), 2).alias("avg_genre_popularity"))
                .orderBy(F.col("avg_genre_popularity").desc())
                .limit(5)
    )
    
    top_genres_list = [row["track_genre"] for row in top_genres.collect()]
    
    df_top = df_clean.filter(F.col("track_genre").isin(top_genres_list))
    
    df_top = df_top.withColumn(
        "tempo_range",
        F.when(F.col("tempo") < 100, "<100 BPM")
         .when((F.col("tempo") >= 100) & (F.col("tempo") <= 120), "100-120 BPM")
         .otherwise(">120 BPM")
    )
    
    grouped = (
        df_top.groupBy("track_genre", "tempo_range")
                .agg(F.round(F.avg("popularity"), 2).alias("avg_popularity"))
    )
    
    pivoted = (
        grouped.groupBy("track_genre")
                .pivot("tempo_range", ["<100 BPM", "100-120 BPM", ">120 BPM"])
                .agg(F.first("avg_popularity"))
    )
    return pivoted

def correlation_explicity_popularity(df):
    result = (
        df.filter(
            F.col("track_genre").isNotNull()
            & F.col("explicit").isNotNull()
            & F.col("popularity").isNotNull()
        )
        .withColumn("popularity", F.col("popularity").cast("double"))
        .select("track_genre", "explicit" , "popularity")
        .groupBy("track_genre", "explicit")
        .agg(F.round(F.avg("popularity"), 2).alias("avg_popularity"))
        .groupBy("track_genre")
        .pivot("explicit", ["TRUE", "FALSE"])
        .agg(F.first("avg_popularity"))
    )
    return (
        result.filter(
            F.col("TRUE").isNotNull()
            & F.col("FALSE").isNotNull()
        )
        .withColumn(
            "explicity_factor",
            F.when(F.col("TRUE") > F.col("FALSE"), "Positive")
            .when(F.col("TRUE") < F.col("FALSE"), "Negative")
            .otherwise("Neutral")
        )
        .withColumnRenamed("TRUE", "avg_popularity_explicit")
        .withColumnRenamed("FALSE", "avg_popularity_non_explicit")
    )
    
def duration_analysis(df):
    df_clean = (
        df.filter(
            F.col("track_name").isNotNull()
            & F.col("danceability").isNotNull()
            & F.col("popularity").isNotNull()
            & F.col("track_genre").isNotNull()
            & F.col("duration_ms").isNotNull()
        )
        .withColumn("popularity", F.col("popularity").cast("double"))
        .select("track_name", "danceability" , "popularity", "track_genre", "duration_ms")
    )
    
    return (
        df_clean.filter(F.col("danceability") > 0.8)
        .orderBy(F.col("duration_ms").desc())
        .limit(10)
        .join(
            df_clean.groupBy("track_genre")
                .agg(F.round(F.avg("popularity"), 2).alias("avg_genre_popularity")),
            on="track_genre",
            how="left"
        )
        .withColumn("popularity_diff", F.round(F.col("popularity") - F.col("avg_genre_popularity"), 2))
        .select("track_name" , "popularity", "track_genre", "avg_genre_popularity", "duration_ms", "popularity_diff")
    )
    
def valence_over_popularity_range(df):
    return (
        df.filter(
        F.col("explicit").isNotNull()
        & F.col("valence").isNotNull()
        & F.col("popularity").isNotNull()    
        )  
        .withColumn("ppopularity", F.col("popularity").cast("double"))
        .select("explicit", "valence", "popularity")
        .withColumn("popularity_scaled", F.col("popularity") / 100)
        .withColumn("popularity_range", F.floor(F.col("popularity_scaled") / 0.1) * 0.1)
        .withColumn("popularity_range", F.round(F.col("popularity_range"), 1))
        .groupBy("explicit", "popularity_range")
        .agg(F.round(F.avg("valence"), 2).alias("avg_valence"))
        .groupBy("popularity_range")
        .pivot("explicit", ["TRUE", "FALSE"])
        .agg(F.first("avg_valence"))
        .withColumnRenamed("TRUE", "avg_valence_explicit")
        .withColumnRenamed("FALSE", "avg_valence_non_explicit")
        .withColumn("valence_diff", F.round(F.col("avg_valence_explicit") - F.col("avg_valence_non_explicit"), 2))
        .orderBy("popularity_range")
    )  
    
def genre_variety(df):
    return (
        df.filter(
            F.col("artists").isNotNull()
            & F.col("popularity").isNotNull()
            & F.col("track_genre").isNotNull()
        )
        .withColumn("popularity", F.col("popularity").cast("double"))
        .withColumn("artist_list", F.split(F.col("artists"), ";"))
        .filter(F.size(F.col("artist_list")) == 1)
        .withColumn("artist", F.col("artist_list")[0])
        .select("artist", "popularity", "track_genre")
        .groupBy("artist")
        .agg(
            F.count("*").alias("song_count"),
            F.round(F.stddev("popularity"), 2).alias("popularity_stddev"),
            F.round(F.avg("popularity"), 2).alias("avg_popularity"),
            F.countDistinct("track_genre").alias("genre_count")
        )
        .filter(F.col("song_count") >= 10) #ovaj dio mijenjati na manje i vece vrijednosti
        .filter(F.col("popularity_stddev") > 0)
        .filter(F.col("avg_popularity") >= 50) #nije mi imalo smisla gledati za nepopularne artiste ovaj podatak
        .orderBy("popularity_stddev", "avg_popularity", ascending=[True, False])
        .limit(30)
    )
    
def intrumental_vs_vocal(df):
    return (
        df.filter(
            F.col("track_genre").isNotNull()
            & F.col("acousticness").isNotNull()
            & F.col("instrumentalness").isNotNull()
            & F.col("popularity").isNotNull()
            & F.col("speechiness").isNotNull()
        )
        .withColumn("popularity", F.col("popularity").cast("double"))
        .select("track_genre", "acousticness", "instrumentalness", "popularity", "speechiness")
        .groupBy("track_genre")
        .agg(
            F.round(F.avg(F.when((F.col("acousticness") > 0.8) & (F.col("instrumentalness") > 0.8), F.col("popularity"))), 2).alias("avg_popularity_instrumental"),
            F.round(F.avg(F.when((F.col("speechiness") > 0.66), F.col("popularity"))), 2).alias("avg_popularity_vocal")
        )
        .withColumn("popularity_diff", F.round(F.col("avg_popularity_instrumental") - F.col("avg_popularity_vocal"), 2))
        #.fillna({"avg_popularity_instrumental": 0, "avg_popularity_vocal": 0})  #ili je bolje filter null vrijednosti
        .filter(F.col("avg_popularity_instrumental").isNotNull() & F.col("avg_popularity_vocal").isNotNull())
        .orderBy("track_genre")
    )
    
schema = StructType(
    [
        StructField("", IntegerType(), True),
        StructField("track_id", StringType(), True),
        StructField("artists", StringType(), True),
        StructField("album_name", StringType(), True),
        StructField("track_name", StringType(), True),
        StructField("popularity", IntegerType(), True),
        StructField("duration_ms", IntegerType(), True),
        StructField("explicit", BooleanType(), True),
        StructField("danceability", DoubleType(), True),
        StructField("energy", DoubleType(), True),
        StructField("key", IntegerType(), True),
        StructField("loudness", DoubleType(), True),
        StructField("mode", IntegerType(), True),
        StructField("speechiness", DoubleType(), True),
        StructField("acousticness", DoubleType(), True),
        StructField("instrumentalness", DoubleType(), True),
        StructField("liveness", DoubleType(), True),
        StructField("valence", DoubleType(), True),
        StructField("tempo", DoubleType(), True),
        StructField("time_signature", IntegerType(), True),
        StructField("track_genre", StringType(), True),
    ]
)

if __name__ == "__main__":
    spark = SparkSession.builder.appName("SpotifyAnalysis").getOrCreate()
    
    df = spark.read.csv("./dataset.csv", header=True, schema=schema, quote='"', escape='"')
    
    print("Sema izgleda ovako:")
    df.printSchema()
    print("Prvih pet redova izgleda ovako:")
    df.show(5)
    print(f"Broj redova: {df.count()} ")
    
    #df.select("mode").distinct().show()
    #df.select("track_genre").distinct().show()

    #for col in df.columns:
    #    distribution_df = df.groupBy(col).count().orderBy("count", ascending=False)
       
    #    output_path = f"output/{col}_distribution.json"
    #    distribution_df.coalesce(1).write.mode("overwrite").json(output_path)
        
    #    print(f"Analiza distribucije podataka za kolonu '{col}' sacuvana na putanji: {output_path}")
       
    results = {
        "collaboraton_analysis": analyse_collaborations(df),
        "breakthrough_songs_analysis": breakthrough_songs_analysis(df),
        "sweet_spot_tempo_analysis" : sweet_spot_tempo_analysis(df),
        "correlation_explicity_popularity" : correlation_explicity_popularity(df),
        "duration_analysis ": duration_analysis(df),
        "valence_over_popularity_range" : valence_over_popularity_range(df),
        "genre_variety" : genre_variety(df),
        "intrumental_vs_vocal" : intrumental_vs_vocal(df)
    }
    
    for key, value in results.items():
        print(f"\nRezultat za {key}:\n")
        value.show(value.count(), False)
        print("\n")