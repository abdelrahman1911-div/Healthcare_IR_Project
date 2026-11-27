
import re


def build_positional_lookup(positional_index):

    rows = positional_index.collect()

    lookup = {}

    for row in rows:
        term = row.term
        document_id = row.document_id
        positions = set(row.positions)

        if term not in lookup:
            lookup[term] = {}

        lookup[term][document_id] = positions

    return lookup


def get_documents_for_term(positional_lookup, term):

    term = term.lower()

    return set(
        positional_lookup.get(term, {}).keys()
    )


def search_term(positional_lookup, query):

    terms = re.findall(
        r"[a-zA-Z0-9]+",
        query.lower()
    )

    if len(terms) != 1:
        return []

    return sorted(
        get_documents_for_term(
            positional_lookup,
            terms[0]
        )
    )


def search_phrase(positional_lookup, query):

    terms = re.findall(
        r"[a-zA-Z0-9]+",
        query.lower()
    )

    if not terms:
        return []

    matching_documents = []

    first_term_documents = get_documents_for_term(
        positional_lookup,
        terms[0]
    )

    for document_id in first_term_documents:

        phrase_found = False

        first_term_positions = positional_lookup[
            terms[0]
        ][document_id]

        for position in first_term_positions:

            if all(
                position + offset in positional_lookup.get(term, {}).get(
                    document_id,
                    set()
                )
                for offset, term in enumerate(terms[1:], start=1)
            ):
                phrase_found = True
                break

        if phrase_found:
            matching_documents.append(document_id)

    return sorted(matching_documents)


def search_boolean_and(positional_lookup, term1, term2):

    documents1 = get_documents_for_term(
        positional_lookup,
        term1
    )

    documents2 = get_documents_for_term(
        positional_lookup,
        term2
    )

    return sorted(documents1 & documents2)


def search_boolean_and_not(positional_lookup, term1, term2):

    documents1 = get_documents_for_term(
        positional_lookup,
        term1
    )

    documents2 = get_documents_for_term(
        positional_lookup,
        term2
    )

    return sorted(documents1 - documents2)
