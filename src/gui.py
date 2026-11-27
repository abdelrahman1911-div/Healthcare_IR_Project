
import re
import time
import streamlit as st

from main import create_spark_session, load_dataset

from positional_index import (
    build_positional_index,
    calculate_term_statistics,
    calculate_cosine_similarity,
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


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Healthcare Information Retrieval",
    page_icon="🏥",
    layout="wide"
)


# =========================================================
# INITIALIZE SPARK AND PROJECT RESOURCES ONCE
# =========================================================

@st.cache_resource(show_spinner="Initializing Spark and preparing the search engine...")
def initialize_project():

    spark = create_spark_session()

    documents_df = load_dataset(spark).cache()
    total_documents = documents_df.count()

    positional_index = build_positional_index(
        documents_df
    ).cache()

    positional_index.count()

    term_statistics = calculate_term_statistics(
        positional_index,
        total_documents
    ).cache()

    term_statistics.count()

    document_vectors = prepare_document_vectors(
        term_statistics,
        documents_df
    )

    idf_table = prepare_idf_table(
        term_statistics
    )

    positional_lookup = build_positional_lookup(
        positional_index
    )

    return {
        "spark": spark,
        "documents_df": documents_df,
        "positional_index": positional_index,
        "term_statistics": term_statistics,
        "document_vectors": document_vectors,
        "idf_table": idf_table,
        "positional_lookup": positional_lookup,
        "total_documents": total_documents,
        "total_terms": len(positional_lookup)
    }


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def spark_rows_to_list(dataframe, limit=200):

    rows = dataframe.limit(limit).collect()

    return [
        row.asDict(recursive=True)
        for row in rows
    ]


def perform_search(
    query,
    search_mode,
    resources
):

    positional_lookup = resources["positional_lookup"]

    if search_mode == "Term Search":

        terms = re.findall(
            r"[a-zA-Z0-9]+",
            query.lower()
        )

        if len(terms) != 1:
            raise ValueError(
                "Term Search requires exactly one term."
            )

        matching_documents = search_term(
            positional_lookup,
            query
        )

    elif search_mode == "Phrase Search":

        matching_documents = search_phrase(
            positional_lookup,
            query
        )

    elif search_mode == "Boolean AND":

        terms = re.findall(
            r"[a-zA-Z0-9]+",
            query.lower()
        )

        if len(terms) != 2:
            raise ValueError(
                "Boolean AND requires exactly two terms."
            )

        matching_documents = search_boolean_and(
            positional_lookup,
            terms[0],
            terms[1]
        )

    elif search_mode == "Boolean AND NOT":

        terms = re.findall(
            r"[a-zA-Z0-9]+",
            query.lower()
        )

        if len(terms) != 2:
            raise ValueError(
                "Boolean AND NOT requires exactly two terms."
            )

        matching_documents = search_boolean_and_not(
            positional_lookup,
            terms[0],
            terms[1]
        )

    else:
        raise ValueError("Invalid search mode.")

    ranking_df = calculate_cosine_similarity(
        query,
        resources["documents_df"],
        resources["idf_table"],
        resources["document_vectors"]
    )

    ranking_rows = ranking_df.collect()

    matching_set = set(matching_documents)

    ranking = []

    for row in ranking_rows:

        ranking.append({
            "Document": row.document_id,
            "Cosine Similarity": round(
                float(row.cosine_similarity),
                6
            ),
            "Boolean / Search Match": (
                "Yes"
                if row.document_id in matching_set
                else "No"
            )
        })

    return matching_documents, ranking


# =========================================================
# LOAD PROJECT
# =========================================================

st.title("🏥 Healthcare Information Retrieval System")

st.caption(
    "A PySpark-based search engine using Positional Inverted Index, "
    "TF-IDF and Cosine Similarity."
)

try:

    resources = initialize_project()

except Exception as error:

    st.error(f"Project initialization failed: {error}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🏥 Healthcare IR")

    st.write("Navigation")

    page = st.radio(
        "Choose a page",
        [
            "Dashboard",
            "Search Engine",
            "Positional Index",
            "TF-IDF Statistics"
        ]
    )

    st.divider()

    st.success("Spark Application Ready")

    st.caption(
        f"Spark Version: {resources['spark'].version}"
    )


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Documents",
        resources["total_documents"]
    )

    col2.metric(
        "Indexed Terms",
        resources["total_terms"]
    )

    col3.metric(
        "Spark Version",
        resources["spark"].version
    )

    st.divider()

    st.subheader("Project Overview")

    st.markdown(
        """
        This system provides healthcare document retrieval through:

        - **Positional Inverted Index**
        - **Term Frequency (TF)**
        - **Document Frequency (DF)**
        - **Inverse Document Frequency (IDF)**
        - **TF-IDF Weighting**
        - **Document Vector Normalization**
        - **Cosine Similarity**
        - **Document Ranking**
        """
    )

    st.subheader("Dataset")

    dataset_rows = spark_rows_to_list(
        resources["documents_df"]
    )

    st.dataframe(
        dataset_rows,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# SEARCH ENGINE
# =========================================================

elif page == "Search Engine":

    st.header("🔎 Search Engine")

    st.write(
        "Enter your query and select the search operation."
    )

    search_mode = st.selectbox(
        "Search Type",
        [
            "Term Search",
            "Phrase Search",
            "Boolean AND",
            "Boolean AND NOT"
        ]
    )

    query = st.text_input(
        "Enter your search query",
        placeholder="Example: patient safety"
    )

    if search_mode == "Term Search":

        st.info(
            "Enter exactly one term. Example: patient"
        )

    elif search_mode == "Phrase Search":

        st.info(
            'Enter a phrase. Example: "medical research"'
        )

    elif search_mode == "Boolean AND":

        st.info(
            "Enter two terms. Example: patient safety"
        )

    else:

        st.info(
            "Enter two terms. Example: patient safety "
            "(find documents containing patient but not safety)"
        )

    if st.button(
        "Search",
        type="primary",
        use_container_width=True
    ):

        if not query.strip():

            st.warning("Please enter a search query.")

        else:

            try:

                start_time = time.perf_counter()

                with st.spinner("Searching documents..."):

                    matching_documents, ranking = perform_search(
                        query,
                        search_mode,
                        resources
                    )

                elapsed_time = (
                    time.perf_counter() - start_time
                )

                st.divider()

                st.subheader("Search Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Matching Documents",
                    len(matching_documents)
                )

                col2.metric(
                    "Execution Time",
                    f"{elapsed_time:.3f} sec"
                )

                if matching_documents:

                    st.success(
                        f"Found {len(matching_documents)} matching documents."
                    )

                    st.write("Matching Documents:")

                    st.write(
                        ", ".join(matching_documents)
                    )

                else:

                    st.warning(
                        "No matching documents found."
                    )

                st.divider()

                st.subheader(
                    "Cosine Similarity & Document Ranking"
                )

                st.caption(
                    "Documents are ranked by cosine similarity, "
                    "from highest to lowest. The match column indicates "
                    "whether each document matched the selected search operation."
                )

                st.dataframe(
                    ranking,
                    use_container_width=True,
                    hide_index=True
                )

                if ranking:

                    st.subheader("Similarity Scores")

                    chart_data = {
                        row["Document"]: row["Cosine Similarity"]
                        for row in ranking
                    }

                    st.bar_chart(chart_data)

            except Exception as error:

                st.error(f"Search Error: {error}")


# =========================================================
# POSITIONAL INDEX
# =========================================================

elif page == "Positional Index":

    st.header("📚 Positional Inverted Index")

    st.write(
        "The positional index stores each term, its document "
        "and the positions where it appears."
    )

    positional_rows = spark_rows_to_list(
        resources["positional_index"]
    )

    st.dataframe(
        positional_rows,
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "Total Unique Terms",
        resources["total_terms"]
    )


# =========================================================
# TF-IDF STATISTICS
# =========================================================

elif page == "TF-IDF Statistics":

    st.header("📊 TF-IDF Statistics")

    st.write(
        "Term statistics calculated using the project formulas."
    )

    statistics_rows = spark_rows_to_list(
        resources["term_statistics"]
    )

    st.dataframe(
        statistics_rows,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Document Vector Lengths")

    from positional_index import calculate_document_vector_lengths

    vector_lengths = calculate_document_vector_lengths(
        resources["term_statistics"]
    )

    st.dataframe(
        spark_rows_to_list(vector_lengths),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("IDF Table")

    st.dataframe(
        spark_rows_to_list(resources["idf_table"]),
        use_container_width=True,
        hide_index=True
    )
