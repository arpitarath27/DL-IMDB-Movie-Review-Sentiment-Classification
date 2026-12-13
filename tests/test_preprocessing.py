from src.preprocessing import clean_text


def test_html_removal_and_lowercase():
    assert clean_text(
        "Great film!<br /><br />I DIDN'T hate it."
    ) == "great film ! i didn't hate it"


def test_empty_input():
    assert clean_text("   ") == ""


def test_punctuation_handling():
    assert clean_text("Not good?!") == "not good ? !"


def test_accent_normalization():
    assert clean_text("A cliché café") == "a cliche cafe"


def test_curly_apostrophe():
    assert clean_text("It’s not bad") == "it's not bad"
