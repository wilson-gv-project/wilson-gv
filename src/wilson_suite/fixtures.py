def get_terms_from_json():
    import json
    from importlib.resources import files

    from wilson_suite.wilson_derive.response_terms import VibPerturbedTerm
    path = files('wilson_suite').joinpath('data_for_tests', 'translated_terms', 'evv.json')
    return [VibPerturbedTerm.from_dict(t) for t in json.loads(path.read_text())['terms']]
