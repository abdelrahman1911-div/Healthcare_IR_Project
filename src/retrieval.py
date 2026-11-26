
import re


def get_documents_for_term(positional_index, term):

    term = term.lower()

    rows = (
        positional_index
        .filter(positional_index.term == term)
        .select("document_id")
        .distinct()
        .collect()
    )

    return {row.document_id for row in rows}


def search_term(positional_index, query):

    terms = re.findall(r"[a-zA-Z0-9]+", query.lower())

    if len(terms) != 1:
        return []

    return sorted(
        get_documents_for_term(positional_index, terms[0])
    )


def search_phrase(positional_index, query):

    terms = re.findall(r"[a-zA-Z0-9]+", query.lower())

    if not terms:
        return []

    required_terms = set(terms)

    rows = (
        positional_index
        .filter(positional_index.term.isin(list(required_terms)))
        .collect()
    )

    index = {}

    for row in rows:
        document_id = row.document_id
        term = row.term
        positions = row.positions

        if document_id not in index:
            index[document_id] = {}

        index[document_id][term] = set(positions)

    matching_documents = []

    for document_id, document_terms in index.items():

        if not all(term in document_terms for term in required_terms):
            continue

        first_term_positions = document_terms[terms[0]]

        for position in first_term_positions:

            phrase_found = True

            for offset, term in enumerate(terms[1:], start=1):

                if position + offset not in document_terms[term]:
                    phrase_found = False
                    break

            if phrase_found:
                matching_documents.append(document_id)
                break

    return sorted(matching_documents)


def search_boolean_and(positional_index, term1, term2):

    documents1 = get_documents_for_term(
        positional_index,
        term1
    )

    documents2 = get_documents_for_term(
        positional_index,
        term2
    )

    return sorted(documents1 & documents2)


def search_boolean_and_not(positional_index, term1, term2):

    documents1 = get_documents_for_term(
        positional_index,
        term1
    )

    documents2 = get_documents_for_term(
        positional_index,
        term2
    )

    return sorted(documents1 - documents2)
