"""I12 model determinism, persistence, threshold sanity, held-out separation."""
import json
import os

import pytest

from voxwarden.nlp.model import Classifier, OvRLogReg
from voxwarden.synth import corpus as C
from voxwarden.train import evaluate_heldout, train_classifier

from .conftest import MODEL_PATH


def _small_model(seed):
    X, Y = C.labelled_utterances("customer", "train", 150, 600, seed=3)
    return OvRLogReg(("optout", "human_request", "hardship")).fit(X, Y, epochs=3, seed=seed)


def test_i12_training_is_deterministic():
    a, b = _small_model(1), _small_model(1)
    assert json.dumps(a.to_dict(), sort_keys=True) == json.dumps(b.to_dict(), sort_keys=True)


def test_save_load_roundtrip(tmp_path, clf):
    p = tmp_path / "m.json"
    clf.save(p)
    c2 = Classifier.load(p)
    assert c2.hash == clf.hash
    for text in ("stop calling me", "pay now or else", "hello"):
        assert c2.score("agent", text) == clf.score("agent", text)


def test_thresholds_ordered(clf):
    for m in (clf.agent, clf.customer):
        for lab, (lo, hi) in m.thresholds.items():
            assert 0.0 <= lo <= hi <= 1.0, lab


def test_family_splits_are_disjoint():
    for fams in list(C.AGENT_FAMILIES.values()) + list(C.CUSTOMER_FAMILIES.values()):
        test = {tuple(f) for f in C.families_for(fams, "test")}
        dev = {tuple(f) for i, f in enumerate(fams) if C.split_of(i, len(fams)) != "test"}
        assert test and dev and not (test & dev)


def test_committed_model_beats_chance_on_heldout(clf):
    """Not a quality claim, a regression guard: held-out precision must stay well above prevalence."""
    m = evaluate_heldout(clf, n_pos=150, n_neg=600)
    for lab, r in m.items():
        prevalence = r["n_pos"] / (r["n_pos"] + r["n_neg"])
        assert r["precision"] is not None and r["precision"] > 2 * prevalence, (lab, r)


@pytest.mark.skipif(os.environ.get("VOXWARDEN_SLOW") != "1", reason="slow (~60s): set VOXWARDEN_SLOW=1")
def test_committed_model_is_reproducible_from_source():
    clf, _ = train_classifier(7)
    assert clf.hash == Classifier.load(MODEL_PATH).hash
