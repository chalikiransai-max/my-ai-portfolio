import io
import os
import json
import re
import difflib

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, BadRequestError


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Library Catalogue Search Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. APPLICATION CONFIGURATION
# ==========================================================

load_dotenv()

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

REQUIRED_COLUMNS = [
    "book_id",
    "title",
    "author",
    "subject",
    "level",
    "copies_available",
    "shelf"
]

TEXT_COLUMNS = [
    "book_id",
    "title",
    "author",
    "subject",
    "level",
    "shelf"
]

VALID_LEVELS = ["Beginner", "Intermediate", "Advanced"]
VALID_AVAILABILITY = ["available", "reserve_only", "any"]

MAX_EXPLANATION_BOOKS = 40
MAX_QUERY_LENGTH = 300


# ==========================================================
# 3. STREAMLIT VERSION-SAFE HELPERS
# ==========================================================

def show_dataframe(data, **kwargs):
    """Display a dataframe full-width on both old and new Streamlit."""
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kwargs)


# ==========================================================
# 4. API KEY / CLIENT
# ==========================================================

def get_api_key():
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        secret_key = None

    return secret_key or os.getenv("GROQ_API_KEY")


def get_groq_client():
    api_key = get_api_key()

    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY "
            "to Streamlit Secrets or your local .env file."
        )

    return Groq(api_key=api_key)


# ==========================================================
# 5. LLM CALL + JSON HANDLING
# ==========================================================

def extract_json(response_text):
    if not response_text or not response_text.strip():
        raise ValueError("AI returned an empty response.")

    response_text = response_text.strip()

    # Remove Markdown code fences if present
    response_text = re.sub(
        r"^```(?:json)?\s*", "", response_text, flags=re.IGNORECASE
    )
    response_text = re.sub(r"\s*```$", "", response_text)

    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("AI returned invalid JSON.")

    try:
        data = json.loads(response_text[start:end + 1])
    except json.JSONDecodeError:
        raise ValueError("AI returned invalid JSON.")

    if not isinstance(data, dict):
        raise ValueError("AI returned invalid JSON.")

    return data


def request_json(client, system_prompt, user_prompt,
                 max_tokens, temperature, attempts=2):
    """Call the model and return parsed JSON, retrying on bad output."""

    last_error = None

    for _ in range(attempts):

        kwargs = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_completion_tokens": max_tokens
        }

        try:
            # Keep reasoning short so tokens are left for the JSON answer
            response = client.chat.completions.create(
                reasoning_effort="low", **kwargs
            )
        except BadRequestError:
            # Model does not support reasoning_effort
            response = client.chat.completions.create(**kwargs)

        try:
            return extract_json(response.choices[0].message.content)
        except ValueError as e:
            last_error = e

    raise last_error


# ==========================================================
# 6. CSV VALIDATION AND PROCESSING
# ==========================================================

def read_csv_bytes(file_bytes):
    last_error = None

    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(
                io.BytesIO(file_bytes),
                dtype=str,
                encoding=encoding
            )
        except UnicodeDecodeError as e:
            last_error = e
        except Exception as e:
            raise ValueError(f"Unable to read CSV file: {e}")

    raise ValueError(f"Unable to read CSV file: {last_error}")


@st.cache_data(show_spinner=False)
def load_dataset(file_bytes):

    df = read_csv_bytes(file_bytes)

    if df.empty:
        raise ValueError("The uploaded CSV file is empty.")

    # Normalise header names (spaces / capitalisation)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Drop completely blank rows
    df = df.dropna(how="all").reset_index(drop=True)

    if df.empty:
        raise ValueError("The uploaded CSV file is empty.")

    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna("").astype(str).str.strip()

    for column in TEXT_COLUMNS:
        if (df[column] == "").any():
            raise ValueError(
                f"The column '{column}' contains empty values."
            )

    if df["book_id"].str.casefold().duplicated().any():
        raise ValueError(
            "Duplicate book_id values found. "
            "Each book must have a unique ID."
        )

    df["copies_available"] = pd.to_numeric(
        df["copies_available"], errors="coerce"
    )

    if df["copies_available"].isna().any():
        raise ValueError("copies_available must contain valid numbers.")

    if (df["copies_available"] < 0).any() or (
        df["copies_available"] % 1 != 0
    ).any():
        raise ValueError(
            "copies_available must contain non-negative whole numbers."
        )

    df["copies_available"] = df["copies_available"].astype(int)

    df["level"] = df["level"].str.title()

    invalid_levels = [
        level for level in df["level"].unique()
        if level not in VALID_LEVELS
    ]

    if invalid_levels:
        raise ValueError(
            "Invalid book levels found: "
            + ", ".join(invalid_levels)
            + ". Allowed levels: Beginner, Intermediate, Advanced."
        )

    return df


# ==========================================================
# 7. AI NATURAL LANGUAGE FILTER EXTRACTION
# ==========================================================

def extract_search_filters(client, query, subjects):

    subject_list = json.dumps(sorted(subjects), ensure_ascii=False)
    safe_query = json.dumps(query, ensure_ascii=False)

    prompt = f"""
You are a library catalogue search assistant.

Convert the student's natural-language request into search filters.

STUDENT REQUEST (JSON string):
{safe_query}

AVAILABLE SUBJECTS IN THE LIBRARY:
{subject_list}

ALLOWED LEVELS:
Beginner, Intermediate, Advanced

RETURN ONLY VALID JSON:

{{
    "subject": null,
    "level": null,
    "availability": "any",
    "related_subjects": []
}}

RULES:

1. Subject must match an existing subject from the supplied
   catalogue subject list.
2. If the student misspells a subject or uses an abbreviation,
   identify the closest intended subject when possible.
3. If the subject is not clear, return null.
4. Level must be Beginner, Intermediate, Advanced, or null.
5. Availability must be exactly one of:
   "available", "reserve_only", "any".
6. Use "available" for requests such as: available now,
   in stock, can borrow.
7. Use "reserve_only" for requests such as: unavailable,
   out of stock, reserve only, available for reservation,
   want to reserve.
8. Use "any" if availability is not specified.
9. Suggest related subjects only from the supplied subject list.
10. Do not generate book titles, authors, IDs, shelf locations,
    or availability claims.
11. Return no explanation outside the JSON object.
"""

    data = request_json(
        client,
        system_prompt=(
            "You convert natural-language library requests into "
            "valid search filters. Follow the supplied catalogue exactly."
        ),
        user_prompt=prompt,
        max_tokens=2000,
        temperature=0
    )

    subject = data.get("subject")
    level = data.get("level")
    availability = data.get("availability") or "any"
    related = data.get("related_subjects") or []

    if subject is not None and not isinstance(subject, str):
        subject = None

    if isinstance(subject, str):
        subject = subject.strip() or None

    if level is not None:
        if not isinstance(level, str):
            level = None
        else:
            level = level.strip().title()
            if level not in VALID_LEVELS:
                level = None

    if not isinstance(availability, str):
        availability = "any"

    availability = availability.strip().lower()

    if availability not in VALID_AVAILABILITY:
        availability = "any"

    if not isinstance(related, list):
        related = []

    return {
        "subject": subject,
        "level": level,
        "availability": availability,
        "related_subjects": related
    }


# ==========================================================
# 8. SUBJECT MATCHING
# ==========================================================

def match_catalogue_subject(requested_subject, subjects):

    if not requested_subject:
        return None

    requested = requested_subject.strip().casefold()

    if not requested:
        return None

    folded = {subject.casefold(): subject for subject in subjects}

    # Exact match (case-insensitive)
    if requested in folded:
        return folded[requested]

    # Partial match
    partial_matches = [
        original
        for key, original in folded.items()
        if requested in key or key in requested
    ]

    if len(partial_matches) == 1:
        return partial_matches[0]

    # Typo correction (case-insensitive)
    close = difflib.get_close_matches(
        requested, list(folded.keys()), n=1, cutoff=0.6
    )

    if close:
        return folded[close[0]]

    return None


# ==========================================================
# 9. PANDAS-BASED BOOK FILTERING
# ==========================================================

def filter_books(df, filters):

    result = df.copy()
    matched_subject = None

    if filters["subject"]:

        subjects = df["subject"].dropna().unique().tolist()

        matched_subject = match_catalogue_subject(
            filters["subject"], subjects
        )

        if matched_subject:
            result = result[
                result["subject"].str.casefold()
                == matched_subject.casefold()
            ]
        else:
            result = result.iloc[0:0]

    if filters["level"]:
        result = result[result["level"] == filters["level"]]

    if filters["availability"] == "available":
        result = result[result["copies_available"] > 0]

    elif filters["availability"] == "reserve_only":
        result = result[result["copies_available"] == 0]

    # Available books first, then alphabetical
    result = result.assign(
        _in_stock=(result["copies_available"] > 0)
    ).sort_values(
        by=["_in_stock", "title"],
        ascending=[False, True]
    ).drop(columns="_in_stock")

    return result.reset_index(drop=True), matched_subject


# ==========================================================
# 10. AI-GENERATED RESULT EXPLANATIONS
# ==========================================================

def generate_explanations(client, query, filters, books):

    explanations = {}

    if books.empty:
        return explanations

    candidates = books[
        ["book_id", "title", "author", "subject", "level"]
    ].head(MAX_EXPLANATION_BOOKS)

    book_records = candidates.to_dict(orient="records")

    public_filters = {
        "subject": filters["subject"],
        "level": filters["level"],
        "availability": filters["availability"]
    }

    prompt = f"""
You are a professional library search assistant.

STUDENT REQUEST (JSON string):
{json.dumps(query, ensure_ascii=False)}

SEARCH FILTERS:
{json.dumps(public_filters, ensure_ascii=False)}

MATCHING BOOK RECORDS:
{json.dumps(book_records, ensure_ascii=False)}

TASK:

Write one short sentence explaining why each supplied book
matches the student's request.

RULES:

- Use only the information in the supplied records.
- Never invent book details, authors or titles.
- Never claim that a book is available.
- Do not make availability assumptions.
- Return exactly one explanation for each supplied book.
- Use the exact book_id supplied.

RETURN ONLY JSON:

{{
    "explanations": [
        {{
            "book_id": "exact_id_from_input",
            "reason": "One-line explanation"
        }}
    ]
}}
"""

    data = request_json(
        client,
        system_prompt=(
            "Generate short, evidence-based explanations "
            "using only supplied book records."
        ),
        user_prompt=prompt,
        max_tokens=6000,
        temperature=0.2
    )

    explanation_list = data.get("explanations", [])

    if not isinstance(explanation_list, list):
        raise ValueError("Invalid AI explanation response.")

    valid_ids = set(candidates["book_id"].astype(str))

    for item in explanation_list:

        if not isinstance(item, dict):
            continue

        book_id = str(item.get("book_id", "")).strip()
        reason = item.get("reason", "")

        if (
            book_id in valid_ids
            and isinstance(reason, str)
            and reason.strip()
        ):
            explanations[book_id] = reason.strip()

    return explanations


# ==========================================================
# 11. RELATED SUBJECT VALIDATION
# ==========================================================

def get_related_subjects(ai_suggestions, catalogue_subjects):

    valid_subjects = {s.casefold(): s for s in catalogue_subjects}

    suggestions = []

    for suggestion in ai_suggestions:

        if not isinstance(suggestion, str):
            continue

        actual_subject = valid_subjects.get(suggestion.strip().casefold())

        if actual_subject and actual_subject not in suggestions:
            suggestions.append(actual_subject)

    return suggestions[:5]


# ==========================================================
# 12. DISPLAY SEARCH RESULTS
# ==========================================================

def display_results(result):

    books = result["books"]
    explanations = result["explanations"]
    filters = result["filters"]
    matched_subject = result["matched_subject"]
    subjects = result["subjects"]

    st.subheader("Search Results")

    st.caption(
        f"Search filters: "
        f"Subject: {matched_subject or 'All'} | "
        f"Level: {filters['level'] or 'All'} | "
        f"Availability: {filters['availability']}"
    )

    with st.expander("View AI Search Filters", expanded=False):
        st.json(filters)

    if result["explanation_error"]:
        st.info(
            "AI explanations could not be generated, so standard "
            "descriptions are shown instead."
        )

    # ---------- No results ----------
    if books.empty:

        st.warning("No books matched your search criteria.")

        related = get_related_subjects(
            filters["related_subjects"], subjects
        )

        if related:
            st.subheader("💡 Related Subjects in This Catalogue")
            st.write("You can try searching for:")
            for subject in related:
                st.markdown(f"- **{subject}**")
        else:
            st.info(
                "Try another search using one of these "
                "available subjects:"
            )
            st.write(", ".join(subjects))

        return

    # ---------- Metrics ----------
    total_results = len(books)
    available_count = int((books["copies_available"] > 0).sum())
    reserve_count = int((books["copies_available"] == 0).sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Matching Books", total_results)
    col2.metric("Available Books", available_count)
    col3.metric("Reserve Only", reserve_count)

    if total_results > MAX_EXPLANATION_BOOKS:
        st.caption(
            f"AI explanations are generated for the first "
            f"{MAX_EXPLANATION_BOOKS} books; the rest show a "
            f"standard description."
        )

    # ---------- Table ----------
    display_df = books.copy()

    display_df["Availability"] = display_df["copies_available"].apply(
        lambda copies: (
            f"Available ({copies} {'copy' if copies == 1 else 'copies'})"
            if copies > 0
            else "Reserve only"
        )
    )

    def fallback_reason():
        parts = []

        if matched_subject:
            parts.append(f"matches the {matched_subject} subject")

        if filters["level"]:
            parts.append(f"matches the {filters['level']} level")

        if not parts:
            parts.append("matches the catalogue search criteria")

        return "This book " + " and ".join(parts) + "."

    fallback = fallback_reason()

    display_df["Why This Matches"] = (
        display_df["book_id"].astype(str).map(explanations)
    )

    display_df["Why This Matches"] = display_df["Why This Matches"].apply(
        lambda reason: (
            reason
            if isinstance(reason, str) and reason.strip()
            else fallback
        )
    )

    result_columns = [
        "title",
        "author",
        "subject",
        "level",
        "shelf",
        "Availability",
        "Why This Matches"
    ]

    show_dataframe(
        display_df[result_columns],
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Book Title"),
            "author": st.column_config.TextColumn("Author"),
            "subject": st.column_config.TextColumn("Subject"),
            "level": st.column_config.TextColumn("Level"),
            "shelf": st.column_config.TextColumn("Shelf Location"),
            "Availability": st.column_config.TextColumn("Availability"),
            "Why This Matches": st.column_config.TextColumn(
                "Why This Book Matches", width="large"
            )
        }
    )

    # ---------- Reserve-only list ----------
    reserve_only_books = books[books["copies_available"] == 0]

    if not reserve_only_books.empty:

        st.subheader("📌 Reserve Only Books")

        for _, book in reserve_only_books.iterrows():
            st.warning(
                f"**{book['title']}** — "
                f"{book['author']} | "
                f"Shelf: {book['shelf']} | "
                f"Reserve only"
            )

    # ---------- Download ----------
    csv_data = display_df[result_columns].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Search Results",
        data=csv_data,
        file_name="library_search_results.csv",
        mime="text/csv"
    )


# ==========================================================
# 13. MAIN USER INTERFACE
# ==========================================================

st.title("📚 Library Catalogue Search Assistant")

st.markdown(
    """
    Find books in your college library using
    **natural-language search powered by AI**.

    Describe what you need, and the assistant will
    identify matching books from the uploaded catalogue.
    """
)

st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("📚 Library Assistant")

    st.write("Search your library catalogue intelligently.")

    st.divider()

    st.subheader("How to Search")

    st.markdown(
        """
        Try these examples:

        - Beginner book on DBMS available now
        - Advanced Python books
        - Intermediate networking books
        - Books on artificial intelligence
        - DBMS books available for reservation
        """
    )

    st.divider()

    st.caption("Powered by Streamlit, Pandas and Groq AI.")


# ==========================================================
# 14. CSV UPLOAD
# ==========================================================

st.subheader("1. Upload Library Catalogue")

uploaded_file = st.file_uploader(
    "Choose library_catalogue.csv",
    type=["csv"],
    help=(
        "CSV must contain book_id, title, author, "
        "subject, level, copies_available and shelf."
    )
)

if uploaded_file is None:

    # Clear old results when the file is removed
    st.session_state.pop("search_result", None)
    st.session_state.pop("dataset_key", None)

    st.info(
        "Upload your library catalogue CSV file to start searching."
    )

    st.markdown(
        """
        **Required CSV columns:**

        `book_id`, `title`, `author`, `subject`,
        `level`, `copies_available`, `shelf`
        """
    )

    st.stop()


# ==========================================================
# 15. PROCESS DATASET
# ==========================================================

file_bytes = uploaded_file.getvalue()

try:
    df = load_dataset(file_bytes)

except ValueError as e:
    st.error(str(e))
    st.stop()

except Exception as e:
    st.error(f"Unexpected dataset error: {e}")
    st.stop()


# Reset stored results if a different file is uploaded
dataset_key = f"{uploaded_file.name}-{len(file_bytes)}-{hash(file_bytes)}"

if st.session_state.get("dataset_key") != dataset_key:
    st.session_state["dataset_key"] = dataset_key
    st.session_state.pop("search_result", None)


if len(df) < 120:
    st.warning(
        f"Your dataset contains {len(df)} rows. "
        "The assignment recommends a minimum of 120 rows."
    )

st.success(f"Catalogue loaded successfully: {len(df)} books.")


# ==========================================================
# 16. DATASET PREVIEW AND STATISTICS
# ==========================================================

with st.expander("View Complete Library Catalogue", expanded=False):
    show_dataframe(df, hide_index=True)

total_books = len(df)
available_titles = int((df["copies_available"] > 0).sum())
reserve_titles = int((df["copies_available"] == 0).sum())
total_copies = int(df["copies_available"].sum())

col1, col2, col3, col4 = st.columns(4)

col1.metric("Book Titles", total_books)
col2.metric("Available Titles", available_titles)
col3.metric("Reserve Only", reserve_titles)
col4.metric("Total Available Copies", total_copies)

st.divider()


# ==========================================================
# 17. NATURAL LANGUAGE SEARCH
# ==========================================================

st.subheader("2. Search Your Books")

with st.form("search_form"):

    search_query = st.text_input(
        "What kind of book are you looking for?",
        placeholder="Example: beginner book on DBMS available now",
        max_chars=MAX_QUERY_LENGTH
    )

    search_button = st.form_submit_button(
        "🔍 Search Library",
        type="primary"
    )


if search_button:

    if not search_query.strip():

        st.warning("Please enter a search request.")

    else:

        try:
            client = get_groq_client()

            subjects = sorted(df["subject"].dropna().unique().tolist())

            # Step 1: AI extracts filters
            with st.spinner("Understanding your search request..."):
                filters = extract_search_filters(
                    client, search_query.strip(), subjects
                )

            # Step 2: Pandas filters the real CSV data
            filtered_books, matched_subject = filter_books(df, filters)

            # Step 3: AI explanations (failure must not break the search)
            explanations = {}
            explanation_error = False

            if not filtered_books.empty:
                with st.spinner(
                    "Generating explanations for matching books..."
                ):
                    try:
                        explanations = generate_explanations(
                            client,
                            search_query.strip(),
                            filters,
                            filtered_books
                        )
                    except Exception:
                        explanation_error = True

            st.session_state["search_result"] = {
                "books": filtered_books,
                "explanations": explanations,
                "explanation_error": explanation_error,
                "filters": filters,
                "matched_subject": matched_subject,
                "subjects": subjects
            }

        except ValueError as e:
            st.session_state.pop("search_result", None)
            st.error(str(e))

        except Exception as e:
            st.session_state.pop("search_result", None)
            st.error("AI Search Failed")
            st.write("Actual Error:")
            st.exception(e)


# Results are rendered from session state so they survive reruns
# (for example when the download button is clicked).
if "search_result" in st.session_state:
    display_results(st.session_state["search_result"])


# ==========================================================
# 18. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Library Catalogue Search Assistant | "
    "Generative AI Mini-Project AI-10"
)

st.caption("Built with Python, Streamlit, Pandas and Groq API.")
