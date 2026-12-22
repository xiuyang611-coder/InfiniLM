# -*- coding: utf-8 -*-
"""Offline contract tests for gemma4_unified (no model weights or GPU required).

These tests validate lightweight repository wiring, placeholder/audio math, and
tied-embedding configuration contracts directly against the source tree so CI
and developer machines without 12B weights still get real signal. Tests that
need optional runtime dependencies (torch / PIL / transformers) skip cleanly
when those packages are absent.
"""

import ast
import io
import math
import pathlib
import wave

import _gemma4_unified_test_utils as utils
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _load_builtin_processors() -> dict:
    source = (REPO_ROOT / "python/infinilm/processors/processor.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_BUILTIN_PROCESSORS":
                    return ast.literal_eval(node.value)
    raise AssertionError("_BUILTIN_PROCESSORS table not found in processor.py")


def test_builtin_processor_registry_contains_gemma4_unified():
    registry = _load_builtin_processors()
    assert registry.get("gemma4_unified") == (
        "gemma4_unified_processor",
        "Gemma4UnifiedProcessor",
    )


def test_modeling_utils_tie_key_contract():
    source = (REPO_ROOT / "python/infinilm/modeling_utils.py").read_text(
        encoding="utf-8"
    )
    assert 'model_type == "gemma4_unified"' in source
    assert 'tie_embedding_key = "model.language_model.embed_tokens.weight"' in source


def test_audio_wav_helper_matches_640_sample_framing():
    seconds = 1.0
    wav_bytes = utils.make_test_wav_bytes(seconds=seconds)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        frames = wav.getnframes()
    assert frames == 16000
    assert utils.audio_token_frames(seconds) == math.ceil(frames / 640)


def test_find_runs_and_mm_token_ordering():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from infinilm.processors.gemma4_unified_processor import (
        Gemma4UnifiedProcessor,
        _find_runs,
    )

    img_id = 258880
    aud_id = 258881
    ids = [2, 10, img_id, img_id, img_id, 11, 12, aud_id, aud_id, 13]
    assert _find_runs(ids, img_id) == [(2, 5)]
    assert _find_runs(ids, aud_id) == [(7, 9)]

    proc = object.__new__(Gemma4UnifiedProcessor)
    proc.image_token_id = img_id
    proc.audio_token_id = aud_id

    entries = proc.get_mm_token_index_list(
        ids, image_ids=["img-0"], audio_ids=["aud-0"]
    )
    assert entries == [
        {"start_index": 2, "end_index": 4, "identifier": "img-0"},
        {"start_index": 7, "end_index": 8, "identifier": "aud-0"},
    ]

    with pytest.raises(RuntimeError, match="image placeholder run count"):
        proc.get_mm_token_index_list(ids, image_ids=[], audio_ids=["aud-0"])
    with pytest.raises(RuntimeError, match="audio placeholder run count"):
        proc.get_mm_token_index_list(ids, image_ids=["img-0"], audio_ids=[])


def test_audio_url_decoding_and_text_first_order():
    pytest.importorskip("PIL")
    from infinilm.multimodal.multimodal import resolve_multimodal_inputs

    wav_bytes = utils.make_test_wav_bytes(seconds=0.2)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe."},
                {
                    "type": "audio_url",
                    "audio_url": {"url": utils.wav_data_uri(wav_bytes)},
                },
            ],
        }
    ]
    resolved = resolve_multimodal_inputs(messages)
    assert len(resolved["audios"]) == 1
    assert resolved["audios"][0].dtype == "float32"
    assert resolved["audios"][0].size == 3200
    assert resolved["audio_urls"][0].startswith("data:audio:")
