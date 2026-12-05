"""Portable copy of the word-level preprocessing from the Rolingo Colab notebook."""

from functools import lru_cache
import gzip
from itertools import product
import json
import re

from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein


def load_colab_normaliser(path):
    """Restore the training resources used by the notebook's normalization functions."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported Colab preprocessing export.")

    base_words = set(data["base_words"])
    english_base_words = set(data["english_base_words"])
    blocked_context_words = set(data["blocked_context_words"])
    lexicalised_reduplication_words = set(data["lexicalised_reduplication_words"])
    protected_alphanumeric_words = set(data["protected_alphanumeric_words"])
    protected_training_words = set(data["protected_training_words"])
    custom_lexicon_lookup = data["custom_lexicon_lookup"]
    spelling_vocabulary = data["spelling_vocabulary"]
    training_word_frequency = data["training_word_frequency"]
    REPEATED_CHARACTER_PATTERN = re.compile(*data["REPEATED_CHARACTER_PATTERN"])
    NUMERIC_REDUPLICATION_PATTERN = re.compile(*data["NUMERIC_REDUPLICATION_PATTERN"])

    def normalise_word(word):

        # Validate input
        if not isinstance(word, str):

            return {
                "original_word": word,
                "normalised_word": "",
                "lexicon_lemma": None,
                "language": "Unknown",
                "method": "Invalid Input"
            }

        # Prepare lookup key
        key = word.strip().casefold()

        # Preserve empty input
        if not key:

            return {
                "original_word": word,
                "normalised_word": "",
                "lexicon_lemma": None,
                "language": "Unknown",
                "method": "Empty Input"
            }

        # Preserve words requiring contextual interpretation
        if key in blocked_context_words:

            return {
                "original_word": word,
                "normalised_word": key,
                "lexicon_lemma": None,
                "language": "Unknown",
                "method": "Context Required"
            }

        # Apply approved lexicon mapping
        if key in custom_lexicon_lookup:

            entry = custom_lexicon_lookup[key]

            return {
                "original_word": word,
                "normalised_word": entry["normalised_word"],
                "lexicon_lemma": entry["lemma"],
                "language": entry["language"],
                "method": entry["source"]
            }

        # Preserve unresolved words for later processing
        return {
            "original_word": word,
            "normalised_word": key,
            "lexicon_lemma": None,
            "language": "Unknown",
            "method": "Unchanged"
        }


    def has_repeated_characters(word):

        if not isinstance(word, str):
            return False

        return bool(
            REPEATED_CHARACTER_PATTERN.search(word)
        )


    def generate_spelling_candidates(word, max_candidates=64):

        if not isinstance(word, str) or not word:
            return set()

        key = word.casefold()

        # Extract repeated and non-repeated character groups
        character_groups = re.findall(
            r"((.)\2*)",
            key
        )

        candidate_options = []

        for group, character in character_groups:

            repetition_count = len(group)

            # Preserve non-repeated characters
            if repetition_count == 1:

                candidate_options.append([character])

            # Generate one-letter and two-letter alternatives
            else:

                candidate_options.append([
                    character,
                    character * 2
                ])

        # Generate alternative combinations
        candidates = set()

        for combination in product(*candidate_options):

            candidate = "".join(combination)

            candidates.add(candidate)

            # Limit candidate generation
            if len(candidates) >= max_candidates:
                break

        # Remove the original word
        candidates.discard(key)

        return candidates


    def correct_expressive_spelling(word):

        if not isinstance(word, str) or not word.strip():

            return {
                "corrected_word": "",
                "status": "Invalid Input",
                "valid_candidates": []
            }

        key = word.strip().casefold()

        # Preserve context-dependent words
        if key in blocked_context_words:

            return {
                "corrected_word": key,
                "status": "Context Required",
                "valid_candidates": []
            }

        # Preserve recognised words
        if is_known_word(key):

            return {
                "corrected_word": key,
                "status": "Known Word Preserved",
                "valid_candidates": []
            }

        # Skip words without repeated characters
        if not has_repeated_characters(key):

            return {
                "corrected_word": key,
                "status": "No Repeated Characters",
                "valid_candidates": []
            }

        # Generate possible corrections
        candidates = generate_spelling_candidates(key)

        # Validate candidates against lexical resources
        valid_candidates = sorted([
            candidate
            for candidate in candidates
            if is_known_word(candidate)
            and candidate not in blocked_context_words
        ])

        # Apply correction only when one valid candidate exists
        if len(valid_candidates) == 1:

            return {
                "corrected_word": valid_candidates[0],
                "status": "Expressive Spelling Corrected",
                "valid_candidates": valid_candidates
            }

        # Preserve ambiguous candidates
        if len(valid_candidates) > 1:

            return {
                "corrected_word": key,
                "status": "Ambiguous Correction",
                "valid_candidates": valid_candidates
            }

        # Preserve words without a valid correction
        return {
            "corrected_word": key,
            "status": "No Valid Correction",
            "valid_candidates": []
        }


    def hybrid_normalise_word(word):

        # Apply existing lexicon-based normalisation
        result = normalise_word(word)

        # Preserve resolved or context-dependent results
        if result["method"] != "Unchanged":

            return result

        # Apply expressive spelling correction
        spelling_result = correct_expressive_spelling(
            result["normalised_word"]
        )

        corrected_word = spelling_result["corrected_word"]

        # Apply correction if a unique valid candidate exists
        if spelling_result["status"] == "Expressive Spelling Corrected":

            # Perform lexicon lookup again after correction
            corrected_result = normalise_word(corrected_word)

            if corrected_result["method"] in {
                "Custom Lexicon",
                "Additional Mapping"
            }:

                corrected_result["original_word"] = word

                corrected_result["method"] = (
                    "Expressive Spelling + Lexicon"
                )

                return corrected_result

            # Determine language using dictionary membership
            in_malay = corrected_word in base_words
            in_english = corrected_word in english_base_words

            if in_malay and not in_english:

                language = "Malay"

            elif in_english and not in_malay:

                language = "English"

            else:

                language = "Unknown"

            return {
                "original_word": word,
                "normalised_word": corrected_word,
                "lexicon_lemma": None,
                "language": language,
                "method": "Expressive Spelling Correction"
            }

        # Retain the original word when correction is uncertain
        result["method"] = spelling_result["status"]

        return result


    def detect_numeric_reduplication(word):

        if not isinstance(word, str):
            return None

        key = word.strip().casefold()

        match = NUMERIC_REDUPLICATION_PATTERN.fullmatch(key)

        if match:

            return match.group(1)

        return None


    def normalise_numeric_reduplication(word):

        if not isinstance(word, str) or not word.strip():

            return {
                "normalised_word": "",
                "base_form": None,
                "status": "Invalid Input"
            }

        key = word.strip().casefold()

        # Preserve protected alphanumeric expressions
        if key in protected_alphanumeric_words:

            return {
                "normalised_word": key,
                "base_form": None,
                "status": "Protected Alphanumeric"
            }

        # Detect potential numeric reduplication
        base_form = detect_numeric_reduplication(key)

        if base_form is None:

            return {
                "normalised_word": key,
                "base_form": None,
                "status": "Not Numeric Reduplication"
            }

        # Preserve context-sensitive base forms
        if base_form in blocked_context_words:

            return {
                "normalised_word": key,
                "base_form": base_form,
                "status": "Context Required"
            }

        # Expand the word only if the base exists
        # in the Malay lexical resource
        if base_form in base_words:

            return {
                "normalised_word": f"{base_form}-{base_form}",
                "base_form": base_form,
                "status": "Numeric Reduplication Expanded"
            }

        # Preserve unresolved alphanumeric words
        return {
            "normalised_word": key,
            "base_form": None,
            "status": "Unverified Base Form"
        }


    def analyse_full_reduplication(word):

        if not isinstance(word, str) or not word.strip():

            return {
                "lemma_candidate": None,
                "status": "Invalid Input"
            }

        key = word.strip().casefold()

        # Preserve lexicalised reduplicated words
        if key in lexicalised_reduplication_words:

            return {
                "lemma_candidate": key,
                "status": "Lexicalised Reduplication Preserved"
            }

        # Split hyphenated word
        parts = key.split("-")

        # Check whether both components are identical
        if len(parts) == 2 and parts[0] == parts[1]:

            base_form = parts[0]

            # Validate the base form
            if base_form in base_words:

                return {
                    "lemma_candidate": base_form,
                    "status": "Full Reduplication Reduced"
                }

            return {
                "lemma_candidate": None,
                "status": "Unverified Reduplication"
            }

        return {
            "lemma_candidate": None,
            "status": "Not Full Reduplication"
        }


    def extended_normalise_word(word):

        # Apply lexicon and expressive spelling normalisation
        result = hybrid_normalise_word(word).copy()

        # Add reduplication information
        result["reduplication_lemma"] = None
        result["reduplication_status"] = "Not Applied"

        # Preserve invalid or context-dependent input
        if result["method"] in {
            "Invalid Input",
            "Empty Input",
            "Context Required"
        }:

            return result

        # Analyse numeric reduplication
        numeric_result = normalise_numeric_reduplication(
            result["normalised_word"]
        )

        # Apply validated numeric reduplication
        if numeric_result["status"] == (
            "Numeric Reduplication Expanded"
        ):

            result["normalised_word"] = (
                numeric_result["normalised_word"]
            )

            result["language"] = "Malay"
            result["method"] = "Numeric Reduplication"

            # Clear any previous lemma hint
            result["lexicon_lemma"] = None

        # Analyse full reduplication after normalisation
        reduplication_result = analyse_full_reduplication(
            result["normalised_word"]
        )

        result["reduplication_lemma"] = (
            reduplication_result["lemma_candidate"]
        )

        result["reduplication_status"] = (
            reduplication_result["status"]
        )

        # Assign Malay language to recognised reduplication
        if reduplication_result["status"] in {
            "Full Reduplication Reduced",
            "Lexicalised Reduplication Preserved"
        }:

            result["language"] = "Malay"

        return result


    def correct_typographical_error(word):

        if not isinstance(word, str) or not word.strip():

            return {
                "corrected_word": "",
                "status": "Invalid Input",
                "candidates": []
            }

        key = word.strip().casefold()

        # Preserve context-sensitive words
        if key in blocked_context_words:

            return {
                "corrected_word": key,
                "status": "Context Required",
                "candidates": []
            }

        # Preserve recognised lexical entries
        if is_known_word(key):

            return {
                "corrected_word": key,
                "status": "Known Word Preserved",
                "candidates": []
            }

        # Preserve short words and non-alphabetic tokens
        if len(key) < 4 or not key.isalpha():

            return {
                "corrected_word": key,
                "status": "Typo Correction Skipped",
                "candidates": []
            }

        # Generate correction candidates
        candidates = generate_typo_candidates(key)

        # Preserve words without correction candidates
        if not candidates:

            return {
                "corrected_word": key,
                "status": "No Typo Candidate",
                "candidates": []
            }

        # Apply a unique candidate
        if len(candidates) == 1:

            return {
                "corrected_word": candidates[0]["candidate"],
                "status": "Unique Typo Correction",
                "candidates": candidates
            }

        # Compare the two highest-ranked candidates
        best_candidate = candidates[0]
        second_candidate = candidates[1]

        best_frequency = best_candidate["training_frequency"]
        second_frequency = second_candidate["training_frequency"]

        # Apply correction only when frequency evidence
        # strongly supports the highest-ranked candidate
        if (
            best_frequency >= 5
            and best_frequency >= 3 * max(second_frequency, 1)
        ):

            return {
                "corrected_word": best_candidate["candidate"],
                "status": "Frequency-based Typo Correction",
                "candidates": candidates
            }

        # Preserve ambiguous words
        return {
            "corrected_word": key,
            "status": "Ambiguous Typo Correction",
            "candidates": candidates
        }


    def integrated_normalise_word(word):

        # Apply existing normalisation pipeline
        result = extended_normalise_word(word).copy()

        # Store typo correction information
        result["typo_status"] = "Not Applied"
        result["typo_candidates"] = []

        # Preserve invalid or context-sensitive input
        if result["method"] in {
            "Invalid Input",
            "Empty Input",
            "Context Required"
        }:

            return result

        # Preserve words already resolved by the lexicon
        # or other normalisation techniques
        if result["method"] in {
            "Custom Lexicon",
            "Additional Mapping",
            "Expressive Spelling Correction",
            "Expressive Spelling + Lexicon",
            "Numeric Reduplication"
        }:

            return result

        # Preserve unresolved expressive spelling ambiguity
        if result["method"] == "Ambiguous Correction":

            return result

        # Preserve recognised reduplication
        if result.get("reduplication_lemma") is not None:

            return result

        # Apply typographical error correction
        typo_result = correct_typographical_error(
            result["normalised_word"]
        )

        result["typo_status"] = typo_result["status"]

        result["typo_candidates"] = [
            item["candidate"]
            for item in typo_result["candidates"][:5]
        ]

        # Apply accepted spelling corrections
        if typo_result["status"] in {
            "Unique Typo Correction",
            "Frequency-based Typo Correction"
        }:

            corrected_word = typo_result["corrected_word"]

            result["normalised_word"] = corrected_word

            result["method"] = "Typographical Error Correction"

            # Clear outdated lemma information
            result["lexicon_lemma"] = None

            # Determine preliminary language information
            in_malay = corrected_word in base_words
            in_english = corrected_word in english_base_words

            if in_malay and not in_english:

                result["language"] = "Malay"

            elif in_english and not in_malay:

                result["language"] = "English"

            else:

                result["language"] = "Unknown"

        return result


    def is_known_word(word):

        if not isinstance(word, str):
            return False

        key = word.strip().casefold()

        return (
            key in base_words
            or key in english_base_words
            or key in custom_lexicon_lookup
            or key in protected_training_words
        )


    def generate_typo_candidates(word, max_distance=1):

        if not isinstance(word, str):
            return []

        key = word.strip().casefold()

        if len(key) < 4 or not key.isalpha():
            return []

        matches = process.extract(
            key,
            spelling_vocabulary,
            scorer=DamerauLevenshtein.distance,
            score_cutoff=max_distance,
            limit=None
        )

        candidates = []

        for candidate, distance, _ in matches:

            if candidate == key:
                continue

            frequency = training_word_frequency.get(
                candidate, 0
            )

            # Require dictionary or training evidence
            if frequency == 0 and candidate not in base_words:
                continue

            candidates.append({
                "candidate": candidate,
                "edit_distance": distance,
                "training_frequency": frequency
            })

        candidates.sort(
            key=lambda x: (
                x["edit_distance"],
                -x["training_frequency"],
                x["candidate"]
            )
        )

        return candidates

    for word, expected in data.get("parity_checks", {}).items():
        result = integrated_normalise_word(word)
        if any(result.get(field) != value for field, value in expected.items()):
            raise ValueError(f"Colab preprocessing parity check failed for {word!r}.")

    return lru_cache(maxsize=4096)(integrated_normalise_word)


def svm_with_reduplication_rule(word, result, prediction):
    """Apply the same verified numeric-reduplication rule as the Colab comparison."""
    if (
        word.strip().endswith("2")
        and result.get("method") == "Numeric Reduplication"
        and result.get("reduplication_status") == "Full Reduplication Reduced"
        and result.get("reduplication_lemma")
    ):
        return result["reduplication_lemma"]
    return prediction
