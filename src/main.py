
import os
import sys
import time

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

from positional_index import (
    build_positional_index,
    calculate_term_statistics,
    calculate_cosine_similarity,
    calculate_document_vector_lengths,
    calculate_normalized_tfidf_matrix,
    calculate_tfidf_matrix,
    prepare_document_vectors,
    prepare_idf_table
)

from retrieval import (
    build_positional_lookup,
    search_term,
    search_phrase,
    search_boolean_and,
    search_boolean_and_not
)


def create_spark_session():

    python_path = sys.executable

    spark = (
        SparkSession.builder
        .appName("Healthcare Information Retrieval")
        .master("local[2]")
        .config("spark.pyspark.python", python_path)
        .config("spark.pyspark.driver.python", python_path)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


def load_dataset(spark):

    project_path = os.path.dirname(os.path.abspath(__file__))
    dataset_folder = os.path.join(project_path, "../datasets")

    documents = []

    for filename in sorted(os.listdir(dataset_folder)):

        if filename.endswith(".txt"):

            file_path = os.path.join(
                dataset_folder,
                filename
            )

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                content = file.read().strip()

            documents.append((filename, content))

    if not documents:
        raise ValueError(
            "No text documents found in the dataset folder."
        )

    return spark.createDataFrame(
        documents,
        ["document_id", "content"]
    )


def print_section(title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_matching_documents(results):

    if results:

        print("Matching Documents:")

        for document in results:
            print("-", document)

    else:
        print("No matching documents found.")


def process_query(
    query,
    search_mode,
    positional_lookup,
    documents_df,
    idf_table,
    document_vectors
):

    matching_documents = []

    if search_mode == "1":

        matching_documents = search_term(
            positional_lookup,
            query
        )

    elif search_mode == "2":

        matching_documents = search_phrase(
            positional_lookup,
            query
        )

    elif search_mode == "3":

        terms = query.split()

        if len(terms) != 2:
            print(
                "Please enter exactly two terms for Boolean AND."
            )
            return

        matching_documents = search_boolean_and(
            positional_lookup,
            terms[0],
            terms[1]
        )

    elif search_mode == "4":

        terms = query.split()

        if len(terms) != 2:
            print(
                "Please enter exactly two terms for Boolean AND NOT."
            )
            return

        matching_documents = search_boolean_and_not(
            positional_lookup,
            terms[0],
            terms[1]
        )

    print_section("SEARCH RESULTS")

    print("Search Query:", query)

    print_matching_documents(matching_documents)

    print_section("COSINE SIMILARITY AND DOCUMENT RANKING")

    print("Search Query:", query)
    print("Ranking: Highest Similarity First")

    ranking = calculate_cosine_similarity(
        query,
        documents_df,
        idf_table,
        document_vectors
    )

    ranking.show(
        n=10,
        truncate=False
    )


def search_menu(
    positional_lookup,
    documents_df,
    idf_table,
    document_vectors
):

    while True:

        print_section(
            "HEALTHCARE INFORMATION RETRIEVAL SEARCH ENGINE"
        )

        print("1. Term Search")
        print("2. Phrase Search")
        print("3. Boolean AND Search")
        print("4. Boolean AND NOT Search")
        print("0. Exit")

        search_mode = input(
            "\nSelect Search Mode: "
        ).strip()

        if search_mode == "0":

            print("\nExiting Search Engine...")
            break

        if search_mode not in ["1", "2", "3", "4"]:

            print("\nInvalid search mode. Please try again.")
            continue

        if search_mode == "1":

            query = input(
                "Enter one search term: "
            ).strip()

            if len(query.split()) != 1:

                print("Please enter exactly one term.")
                continue

        elif search_mode == "2":

            query = input(
                "Enter your phrase: "
            ).strip()

        elif search_mode == "3":

            query = input(
                "Enter two terms separated by a space: "
            ).strip()

        else:

            query = input(
                "Enter two terms separated by a space: "
            ).strip()

        if not query:

            print("Query cannot be empty.")
            continue

        start_time = time.perf_counter()

        try:

            process_query(
                query,
                search_mode,
                positional_lookup,
                documents_df,
                idf_table,
                document_vectors
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            print(
                "\nQuery Execution Time:",
                round(elapsed_time, 3),
                "seconds"
            )

        except Exception as error:

            print("\nSearch Error:", error)


def main():

    spark = None

    df = None
    positional_index = None
    term_statistics = None
    document_vectors = None
    idf_table = None

    total_start = time.perf_counter()

    try:

        # 1. Spark Application

        print_section("1. SPARK APPLICATION")

        spark_start = time.perf_counter()

        spark = create_spark_session()

        print("Spark Version:", spark.version)

        print(
            "Spark Startup Time:",
            round(
                time.perf_counter() - spark_start,
                2
            ),
            "seconds"
        )

        # 2. Dataset Import

        print_section("2. DATASET INFORMATION")

        dataset_start = time.perf_counter()

        df = load_dataset(spark).cache()

        total_documents = df.count()

        print("Total Documents:", total_documents)

        df.show(
            n=20,
            truncate=False
        )

        print(
            "Dataset Loading Time:",
            round(
                time.perf_counter() - dataset_start,
                2
            ),
            "seconds"
        )

        # 3. Positional Inverted Index

        print_section("3. POSITIONAL INVERTED INDEX")

        index_start = time.perf_counter()

        positional_index = build_positional_index(
            df
        ).cache()

        positional_index.count()

        positional_index.show(
            n=100,
            truncate=False
        )

        print(
            "Index Building Time:",
            round(
                time.perf_counter() - index_start,
                2
            ),
            "seconds"
        )

        # 4. TF - DF - IDF - TF-IDF

        print_section(
            "4. TF - DF - IDF - TF-IDF CALCULATIONS"
        )

        statistics_start = time.perf_counter()

        term_statistics = calculate_term_statistics(
            positional_index,
            total_documents
        ).cache()

        term_statistics.count()

        term_statistics.select(
            "term",
            "document_id",
            "tf",
            "df",
            "idf",
            "weighted_tf",
            "tf_idf"
        ).show(
            n=100,
            truncate=False
        )

        print(
            "Statistics Calculation Time:",
            round(
                time.perf_counter() - statistics_start,
                2
            ),
            "seconds"
        )

        # 5. Prepare Document Vectors Once

        print_section("5. DOCUMENT VECTORS PREPARATION")

        vector_start = time.perf_counter()

        document_vectors = prepare_document_vectors(
            term_statistics,
            df
        )

        print(
            "Document Vectors Prepared and Cached Successfully."
        )

        print(
            "Document Vectors Preparation Time:",
            round(
                time.perf_counter() - vector_start,
                2
            ),
            "seconds"
        )

        # 6. Prepare IDF Table Once

        print_section("6. IDF TABLE PREPARATION")

        idf_start = time.perf_counter()

        idf_table = prepare_idf_table(
            term_statistics
        )

        print("IDF Table Prepared and Cached Successfully.")

        print(
            "IDF Table Preparation Time:",
            round(
                time.perf_counter() - idf_start,
                2
            ),
            "seconds"
        )

        # 7. TF-IDF Matrix

        print_section("7. TF-IDF MATRIX")

        tfidf_matrix = calculate_tfidf_matrix(
            term_statistics,
            df
        )

        tfidf_matrix.show(
            n=100,
            truncate=False
        )

        # 8. Document Vector Lengths and Normalization

        print_section("8. DOCUMENT VECTOR LENGTHS")

        normalization_start = time.perf_counter()

        document_vector_lengths, normalized_matrix = (
            calculate_normalized_tfidf_matrix(
                term_statistics,
                df
            )
        )

        document_vector_lengths.show(
            n=20,
            truncate=False
        )

        print_section("9. NORMALIZED TF-IDF MATRIX")

        normalized_matrix.show(
            n=100,
            truncate=False
        )

        print(
            "Normalization Calculation Time:",
            round(
                time.perf_counter() - normalization_start,
                2
            ),
            "seconds"
        )

        # 9. Prepare Positional Lookup Once

        print_section("10. SEARCH INDEX PREPARATION")

        lookup_start = time.perf_counter()

        positional_lookup = build_positional_lookup(
            positional_index
        )

        print("Positional Lookup Prepared Successfully.")

        print(
            "Total Indexed Terms:",
            len(positional_lookup)
        )

        print(
            "Lookup Preparation Time:",
            round(
                time.perf_counter() - lookup_start,
                2
            ),
            "seconds"
        )

        # 10. Interactive Search Engine

        print_section("11. SEARCH ENGINE READY")

        print("Dataset and index are loaded successfully.")
        print("Document vectors are prepared and cached.")
        print("IDF table is prepared and cached.")
        print("Positional lookup is prepared.")
        print("You can now enter your search queries.")

        print(
            "\nInitialization Time:",
            round(
                time.perf_counter() - total_start,
                2
            ),
            "seconds"
        )

        search_menu(
            positional_lookup,
            df,
            idf_table,
            document_vectors
        )

    except Exception as error:

        print("\nApplication Error:", error)
        raise

    finally:

        print_section("CLEANING UP")

        if idf_table is not None:
            idf_table.unpersist()

        if document_vectors is not None:
            document_vectors.unpersist()

        if term_statistics is not None:
            term_statistics.unpersist()

        if positional_index is not None:
            positional_index.unpersist()

        if df is not None:
            df.unpersist()

        if spark is not None:
            spark.stop()

        print("Spark Session Stopped Successfully.")


if __name__ == "__main__":
    main()
