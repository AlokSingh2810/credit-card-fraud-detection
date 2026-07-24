from pathlib import Path


def test_model_exists():

    assert Path(
        "models/best_model.pkl"
    ).exists()



def test_preprocessor_exists():

    assert Path(
        "models/preprocessor.pkl"
    ).exists()