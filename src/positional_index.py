
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel


def build_positional_index(df):

    cleaned_df = df.withColumn(
        "clean_content",
        F.lower(
            F.regexp_replace(
                F.col("content"),
                r"[^a-zA-Z0-9\s]",
                " "
            )
        )
    )

    tokens_df = cleaned_df.select(
        "document_id",
        F.posexplode(
            F.split(
                F.trim(F.col("clean_content")),
                r"\s+"
            )
        ).alias("position", "term")
    ).filter(
        F.col("term") != ""
    )

    positional_index = tokens_df.groupBy(
        "term",
        "document_id"
    ).agg(
        F.sort_array(
            F.collect_list(F.col("position") + 1)
        ).alias("positions")
    ).orderBy(
        "term",
        "document_id"
    )

    return positional_index


def calculate_term_statistics(positional_index, total_documents):

    term_statistics = positional_index.withColumn(
        "tf",
        F.size(F.col("positions"))
    )

    document_frequency = term_statistics.groupBy(
        "term"
    ).agg(
        F.countDistinct("document_id").alias("df")
    )

    term_statistics = term_statistics.join(
        document_frequency,
        on="term",
        how="inner"
    )

    term_statistics = term_statistics.withColumn(
        "idf",
        F.log10(
            F.lit(total_documents) / F.col("df")
        )
    )

    term_statistics = term_statistics.withColumn(
        "weighted_tf",
        1 + F.log10(F.col("tf"))
    )

    term_statistics = term_statistics.withColumn(
        "tf_idf",
        F.col("weighted_tf") * F.col("idf")
    )

    return term_statistics.orderBy("term", "document_id")


def prepare_document_vectors(term_statistics, documents_df):

    # Step 1: Calculate document vector lengths once
    document_norms = term_statistics.groupBy(
        "document_id"
    ).agg(
        F.sqrt(
            F.sum(
                F.pow(F.col("tf_idf"), 2)
            )
        ).alias("document_norm")
    )

    # Step 2: Normalize document TF-IDF weights
    document_vectors = term_statistics.select(
        "term",
        "document_id",
        "tf_idf"
    ).join(
        document_norms,
        on="document_id",
        how="inner"
    ).withColumn(
        "normalized_document_weight",
        F.when(
            F.col("document_norm") > 0,
            F.col("tf_idf") / F.col("document_norm")
        ).otherwise(
            F.lit(0.0)
        )
    ).select(
        "term",
        "document_id",
        "normalized_document_weight"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    # Materialize the cache so it is ready for all queries
    document_vectors.count()

    return document_vectors


def calculate_cosine_similarity(
    query,
    documents_df,
    term_statistics,
    document_vectors
):

    spark = term_statistics.sparkSession

    # Step 1: Create Query DataFrame
    query_df = spark.createDataFrame(
        [(query,)],
        ["query"]
    )

    # Step 2: Clean and tokenize Query
    query_tokens = query_df.select(
        F.explode(
            F.split(
                F.trim(
                    F.regexp_replace(
                        F.lower(F.col("query")),
                        r"[^a-zA-Z0-9\s]",
                        " "
                    )
                ),
                r"\s+"
            )
        ).alias("term")
    ).filter(
        F.col("term") != ""
    )

    # Step 3: Calculate Query TF
    query_tf = query_tokens.groupBy(
        "term"
    ).agg(
        F.count("*").alias("tf")
    )

    # Step 4: Calculate Query Weighted TF
    query_tf = query_tf.withColumn(
        "weighted_tf",
        1 + F.log10(F.col("tf"))
    )

    # Step 5: Get IDF values
    idf_table = term_statistics.select(
        "term",
        "idf"
    ).dropDuplicates(
        ["term"]
    )

    # Step 6: Calculate Query Weights
    query_weights = query_tf.join(
        F.broadcast(idf_table),
        on="term",
        how="inner"
    ).withColumn(
        "query_weight",
        F.col("weighted_tf") * F.col("idf")
    )

    # Step 7: Calculate Query Vector Length
    query_norm = query_weights.agg(
        F.coalesce(
            F.sum(
                F.pow(F.col("query_weight"), 2)
            ),
            F.lit(0.0)
        ).alias("query_norm")
    )

    # Step 8: Calculate Dot Products
    dot_products = query_weights.alias("q").join(
        document_vectors.alias("d"),
        F.col("q.term") == F.col("d.term"),
        "inner"
    ).groupBy(
        F.col("d.document_id")
    ).agg(
        F.sum(
            F.col("q.query_weight") *
            F.col("d.normalized_document_weight")
        ).alias("dot_product")
    )

    # Step 9: Prepare all Documents
    results = documents_df.select(
        "document_id"
    ).distinct().join(
        dot_products,
        on="document_id",
        how="left"
    ).crossJoin(
        query_norm
    )

    # Step 10: Calculate Cosine Similarity
    results = results.withColumn(
        "dot_product",
        F.coalesce(
            F.col("dot_product"),
            F.lit(0.0)
        )
    )

    results = results.withColumn(
        "cosine_similarity",
        F.when(
            F.col("query_norm") > 0,
            F.col("dot_product") / F.sqrt(F.col("query_norm"))
        ).otherwise(
            F.lit(0.0)
        )
    )

    # Step 11: Rank Documents
    return results.select(
        "document_id",
        "cosine_similarity"
    ).orderBy(
        F.desc("cosine_similarity"),
        F.asc("document_id")
    )


def calculate_document_vector_lengths(term_statistics):

    document_vector_lengths = term_statistics.groupBy(
        "document_id"
    ).agg(
        F.sqrt(
            F.sum(
                F.pow(F.col("tf_idf"), 2)
            )
        ).alias("document_vector_length")
    ).orderBy(
        "document_id"
    )

    return document_vector_lengths


def calculate_normalized_tfidf_matrix(
    term_statistics,
    documents_df
):

    # Step 1: Calculate document vector lengths
    document_vector_lengths = calculate_document_vector_lengths(
        term_statistics
    )

    # Step 2: Join TF-IDF weights with document lengths
    normalized_weights = term_statistics.join(
        document_vector_lengths,
        on="document_id",
        how="inner"
    )

    # Step 3: Calculate normalized TF-IDF
    normalized_weights = normalized_weights.withColumn(
        "normalized_tf_idf",
        F.when(
            F.col("document_vector_length") > 0,
            F.col("tf_idf") / F.col("document_vector_length")
        ).otherwise(
            F.lit(0.0)
        )
    )

    # Step 4: Get all document IDs
    document_ids = [
        row.document_id
        for row in documents_df.select("document_id")
        .distinct()
        .orderBy("document_id")
        .collect()
    ]

    # Step 5: Build the normalized TF-IDF matrix
    normalized_matrix = normalized_weights.groupBy(
        "term"
    ).pivot(
        "document_id",
        document_ids
    ).agg(
        F.first("normalized_tf_idf")
    ).na.fill(0.0).orderBy(
        "term"
    )

    return document_vector_lengths, normalized_matrix


def calculate_tfidf_matrix(term_statistics, documents_df):

    document_ids = [
        row.document_id
        for row in documents_df.select("document_id")
        .distinct()
        .orderBy("document_id")
        .collect()
    ]

    tfidf_matrix = term_statistics.groupBy(
        "term"
    ).pivot(
        "document_id",
        document_ids
    ).agg(
        F.first("tf_idf")
    ).na.fill(0.0).orderBy(
        "term"
    )

    return tfidf_matrix
