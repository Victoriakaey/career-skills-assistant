from assistant import config
from assistant.data import DataStore
from assistant.search import search

STORE = DataStore()
NAMES = {sid: s["name"] for sid, s in STORE.skills.items()}
COURSES = list(STORE.courses.values())
JOBS = list(STORE.jobs.values())


def course_ids(query):
    return [r["id"] for r in search(query, COURSES, "skills_taught", NAMES, config.SEARCH_RESULT_LIMIT)]


def test_single_skill_finds_the_course_that_teaches_it():
    assert course_ids("python")[0] == "C03"


def test_multi_word_skill_name_gets_the_skill_bonus_and_is_case_insensitive():
    results = search("Machine Learning", COURSES, "skills_taught", NAMES, 5)
    assert results[0]["id"] == "C05"
    assert "skill:machine-learning" in results[0]["matched_terms"]


def test_hyphenated_skill_id_matches_plain_words():
    assert course_ids("data modeling")[0] == "C02"


def test_job_search_by_role_name():
    results = search("data engineer", JOBS, "required_skills", NAMES, 5)
    assert results[0]["id"] == "J02"


def test_word_forms_match_and_title_outranks_description():
    # 'engineering' must match the title 'Data Engineer' (J02), not the passing mention of
    # 'engineering' in the product manager posting's description (J03).
    assert search("data engineering", JOBS, "required_skills", NAMES, 5)[0]["id"] == "J02"
    # 'management' must match 'Product Manager' (J03), not the skill 'campaign-management' (J05).
    assert search("product management", JOBS, "required_skills", NAMES, 5)[0]["id"] == "J03"


def test_only_stopwords_or_unknown_words_return_nothing():
    assert course_ids("skills and courses") == []
    assert course_ids("basketball") == []


def test_result_limit_is_respected():
    assert len(search("data", COURSES, "skills_taught", NAMES, 2)) <= 2
