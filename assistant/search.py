"""Keyword search over courses and job postings.

Why keyword and not vector search: the catalog is 15 items and its vocabulary is
controlled by the skill taxonomy (courses and jobs reference skill IDs). The model
turns the employee's free-text question into taxonomy terms before it searches,
so exact words are enough, and every hit can be explained by the words it matched.

Words are compared by their stem ('engineering' and 'Engineer' both become 'engin'),
so different forms of the same word still match.

Scoring:
  +2 for each distinct query word found in the item's title
  +1 for each distinct query word found only elsewhere (description, skills)
  +2 for each taxonomy skill whose full name appears in the query and that the item covers
"""
import re

import snowballstemmer

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "for", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "the", "to", "what", "which", "with", "want", "learn",
    "course", "courses", "skill", "skills", "role", "roles", "job", "jobs",
}
TITLE_WEIGHT = 2
SKILL_MATCH_BONUS = 2

_stemmer = snowballstemmer.stemmer("english")


def tokenize(text: str) -> set[str]:
    """Lower-case words minus stopwords, reduced to their stems."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return set(_stemmer.stemWords(words))


def _skill_phrase_hits(query: str, skill_ids: list[str], skill_names: dict[str, str]) -> list[str]:
    """Skills the item covers whose whole name (e.g. 'machine learning') is in the query."""
    query_stems = set(_stemmer.stemWords(re.findall(r"[a-z0-9]+", query.lower())))
    hits = []
    for sid in skill_ids:
        name_stems = set(_stemmer.stemWords(re.findall(r"[a-z0-9]+", skill_names.get(sid, sid).lower())))
        if name_stems and name_stems <= query_stems:
            hits.append(sid)
    return hits


def search(query: str, items: list[dict], skill_field: str,
           skill_names: dict[str, str], limit: int) -> list[dict]:
    """Rank items by keyword overlap with the query.

    items       - courses or jobs
    skill_field - 'skills_taught' for courses, 'required_skills' for jobs
    skill_names - skill id -> display name, so 'machine-learning' also matches 'Machine Learning'
    Returns [{id, score, matched_terms}] for items with score > 0, best first.
    """
    query_words = tokenize(query)
    results = []
    for item in items:
        skill_ids = item[skill_field]
        skill_text = " ".join(f"{sid} {skill_names.get(sid, '')}" for sid in skill_ids)
        title_words = tokenize(item["title"])
        item_words = title_words | tokenize(f"{item['description']} {skill_text}")

        matched_words = sorted(query_words & item_words)
        matched_skills = _skill_phrase_hits(query, skill_ids, skill_names)
        score = (sum(TITLE_WEIGHT if w in title_words else 1 for w in matched_words)
                 + SKILL_MATCH_BONUS * len(matched_skills))
        if score > 0:
            results.append({"id": item["id"], "score": score,
                            "matched_terms": matched_words + [f"skill:{s}" for s in matched_skills]})

    results.sort(key=lambda r: (-r["score"], r["id"]))
    return results[:limit]
