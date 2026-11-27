from __future__ import annotations

import json
import sys
import pytest
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synthetic_training.cache import TeacherCache
from synthetic_training.document_loader import Document, load_documents
from synthetic_training.generate_queries import generate_queries
from synthetic_training.privacy import has_secret_pattern, redact_sensitive
from synthetic_training.schemas import DocumentQuestions, LayaExample, LabelDistribution, ProposedQuestion, QueryBatch
from synthetic_training.split_dataset import split_for_document, split_compatible
from synthetic_training.teacher_client import HubTeacher
from synthetic_training.schemas import LabelBatch
from synthetic_training.teacher_labeler import _validated_labels
from synthetic_training.validate_dataset import validate_file
from synthetic_training import train_laya
from synthetic_training.evaluate import classification
from synthetic_training.replay import mix
from synthetic_training.evaluate_retrieval_pool import evaluate as evaluate_retrieval_pool
from rag_core.search_pipeline import SearchPipeline
from rag_core.laya_shadow import LayaShadow, from_environment


def _example():
    state = "Consulta: como configurar?\nDocumento: Teste\nTrecho: evidência explícita."
    questions = {
        "relevance": {"type": "score", "instructions": "Avalie a evidência.", "criteria": ["Irrelevante", "Relacionado, mas insuficiente", "Responde diretamente"]},
        "sufficient": {"type": "noul", "instructions": "O trecho basta?"},
    }
    gold = {
        "relevance": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
        "sufficient": {"probabilities": {"false": 0.15, "true": 0.85}},
    }
    return {"state": state, "questions": questions, "gold": gold}


def test_laya_schema_accepts_soft_distributions():
    parsed = LayaExample.model_validate(_example())
    assert parsed.gold["relevance"]["probabilities"]["2"] == 0.7


def test_teacher_distributions_are_checked_and_normalized():
    parsed = LabelDistribution(relevance={"0": 0.1, "1": 0.2, "2": 0.71}, sufficient={"false": 0.3, "true": 0.7}, rationale="Evidence points to class 2.")
    assert abs(sum(parsed.relevance.values()) - 1) < 1e-9


def test_invalid_teacher_batch_is_split_and_bad_singleton_is_excluded():
    class Teacher:
        def complete_validated(self, purpose, system, prompt, schema, max_tokens):
            cases = json.loads(prompt.split("\n\n", 1)[1])["cases"]
            if len(cases) > 1 or cases[0]["candidate_id"] == "candidate-bad":
                raise RuntimeError("invalid response")
            return LabelBatch.model_validate({"labels": [{
                "candidate_id": cases[0]["candidate_id"],
                "relevance": {"relevance": {"0": 0.1, "1": 0.2, "2": 0.7},
                              "sufficient": {"false": 0.2, "true": 0.8},
                              "rationale": "Direct evidence"},
            }]})

    def case(identifier):
        return {"candidate_id": identifier, "query": "query", "candidate_title": "title",
                "candidate_area": "Projects", "candidate_text": "evidence"}

    labels = _validated_labels([case("candidate-good"), case("candidate-bad")], Teacher())
    assert set(labels) == {"candidate-good"}


def test_gpu_preparation_refuses_unload_with_comfy_work(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(train_laya, "_gpu_sample", lambda: {"vram_used_mib": 11000, "vram_total_mib": 12282})
    monkeypatch.setattr(train_laya, "_hub_gpu_residents", lambda: {"strata_loaded": ["strata/teacher"]})
    response = Mock()
    response.json.return_value = {"queue_running": [[1]], "queue_pending": []}
    monkeypatch.setattr(train_laya.httpx, "get", lambda *a, **k: response)
    unload = Mock()
    monkeypatch.setattr(train_laya.httpx, "post", unload)
    with pytest.raises(RuntimeError, match="ComfyUI"):
        train_laya.prepare_gpu("strata/teacher")
    unload.assert_not_called()


def test_classification_counts_direct_and_sufficiency_false_negatives():
    rows = [{"expected": {"relevance": 2, "sufficient": True}},
            {"expected": {"relevance": 0, "sufficient": False}}]
    predictions = [{"answers": {"relevance": {"probabilities": {"0": 0.1, "1": 0.8, "2": 0.1}},
                                 "sufficient": {"noul": 0.2}}},
                   {"answers": {"relevance": {"probabilities": {"0": 0.9, "1": 0.05, "2": 0.05}},
                                 "sufficient": {"noul": 0.1}}}]
    metrics = classification(rows, predictions)
    assert metrics['direct_positive_false_negatives'] == 1
    assert metrics['sufficiency']['fn'] == 1
    assert metrics['sufficiency']['tn'] == 1


def test_shadow_disabled_by_default_and_search_falls_back_on_error(monkeypatch):
    monkeypatch.delenv('LAYA_SHADOW', raising=False)
    assert from_environment() is None
    embedder = Mock()
    embedder.embed.return_value = [1.0]
    store = Mock()
    store.search.return_value = [{'text': 'evidence', 'path': 'Projects/a.md', 'score': 0.8}]
    reranker = Mock()
    reranker.rank.return_value = [{'text': 'evidence', 'path': 'Projects/a.md', 'score': 0.8, 'rerank_score': 0.9}]
    shadow = Mock()
    shadow.submit.side_effect = RuntimeError('offline')
    result = SearchPipeline(embedder, store, reranker, laya_shadow=shadow).search_knowledge('question')
    assert result['count'] == 1
    assert result['results'][0]['path'] == 'Projects/a.md'
    assert 'error' not in result


def test_shadow_rejects_non_loopback_or_url_userinfo():
    with pytest.raises(ValueError):
        LayaShadow(url='http://127.0.0.1:1234@external.example/score')
    with pytest.raises(ValueError):
        LayaShadow(url='http://external.example:1234/score')


def test_cuda_oom_retries_in_fresh_directory_without_cpu_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(train_laya, 'SETTINGS', SimpleNamespace(benchmark_root=tmp_path))
    initial = tmp_path / 'model'
    initial.mkdir()
    (initial / 'checkpoint').write_text('preserve')
    calls = []

    def fake_training(args):
        calls.append((args.micro_batch, args.grad_accum, args.max_len, args.out))
        if len(calls) == 1:
            (tmp_path / f'training-{args.run_name}.log').write_text('CUDA out of memory')
            raise RuntimeError('trainer failed')
        return {'device': 'cuda'}

    monkeypatch.setattr(train_laya, 'run_training', fake_training)
    args = SimpleNamespace(out=str(initial), run_name='pilot', oom_retries=2, dry_run=False,
                           micro_batch=2, grad_accum=8, max_len=512)
    result = train_laya.run_with_oom_recovery(args)
    assert result['device'] == 'cuda'
    assert calls[1][:3] == (1, 16, 512)
    assert calls[1][3] != str(initial)
    assert (initial / 'checkpoint').read_text() == 'preserve'


def test_replay_excludes_heldout_documents_and_preserves_provenance():
    def pair(query, source, ident):
        state = f'Consulta (pt): {query}\nTrecho: evidence'
        return ({'state': state}, {'source_path': source, 'candidate_path': source,
                'query_id': ident, 'query_group_id': ident, 'state_sha256': ident,
                'dataset_kind': 'synthetic'})

    new = [pair('como configurar GPU?', 'Projects/train.md', 'new')]
    old = [pair('detalhes do kernel?', 'Projects/old.md', 'old'),
           pair('outra questão?', 'Projects/test.md', 'blocked')]
    heldout = [pair('como instalar BGE?', 'Projects/test.md', 'test')]
    result, report = mix(new, old, heldout, count=2, seed=42)
    assert report['replayed'] == 1
    assert result[1][1]['dataset_kind'] == 'synthetic'
    assert result[1][1]['replay'] is True
    assert all(m['source_path'] != 'Projects/test.md' for _, m in result)


def test_instrumentation_counts_actual_optimizer_and_scaler_calls(monkeypatch):
    import torch
    from synthetic_training.instrumented_train import instrument
    monkeypatch.setattr(torch.optim.AdamW, 'step', torch.optim.AdamW.step)
    monkeypatch.setattr(torch.amp.GradScaler, 'step', torch.amp.GradScaler.step)
    counts = instrument()
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    parameter.square().sum().backward()
    scaler.step(optimizer)
    assert counts == {'optimizer_steps': 1, 'grad_scaler_step_attempts': 1}


def test_pooled_ranking_metrics_include_retrieved_but_missed_positive(tmp_path):
    rows = [{'candidate_id': str(i), 'query_id': 'q1', 'retrieval_rank': i,
             'bge_rank': 12-i, 'document_split': 'test'} for i in range(1, 12)]
    pred = [{'candidate_id': str(i), 'expected': {'relevance': 2 if i == 11 else 0},
             'relevance_probabilities': {'0': 0.0, '1': 0.0, '2': 1.0 if i == 11 else 0.0}}
            for i in range(1, 12)]
    paths = [tmp_path / n for n in ('manifest', 'base', 'pilot')]
    for path, data in zip(paths, (rows, pred, pred)):
        path.write_text(''.join(json.dumps(item) + '\n' for item in data))
    report = evaluate_retrieval_pool(*paths)
    assert report['metrics']['qdrant']['pooled_recall_at_10'] == 0
    assert report['metrics']['qdrant_bge']['pooled_recall_at_10'] == 1


def test_privacy_redacts_credentials_before_checks():
    source = "api_key=abc123 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdefghijklmno"
    clean = redact_sensitive(source)
    assert "abc123" not in clean
    assert "eyJhbGci" not in clean
    assert not has_secret_pattern(clean)


def test_cache_round_trip(tmp_path):
    cache = TeacherCache(tmp_path / "teacher.sqlite")
    key = cache.key("local/model", "label", "system", "prompt")
    cache.put(key, "local/model", "label", {"labels": []})
    assert cache.get(key) == {"labels": []}


def test_teacher_uses_portable_json_contract_and_disables_reasoning(monkeypatch):
    observed = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            content = (
                '{"labels":[{"candidate_id":"candidate-123","relevance":'
                '{"relevance":{"0":0.0,"1":0.1,"2":0.9},'
                '"sufficient":{"false":0.1,"true":0.9},"rationale":"Direct evidence."}}]}'
            )
            return {"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 30}}

    def fake_post(url, json, timeout):
        observed.update(json)
        return Response()

    monkeypatch.setattr("synthetic_training.teacher_client.httpx.post", fake_post)
    result = HubTeacher("ninfer/test-model").complete_validated(
        "label_candidates", "Return JSON.", "Score candidate-123.", LabelBatch
    )
    assert result.labels[0].candidate_id == "candidate-123"
    assert observed["reasoning_effort"] == "none"
    assert "response_format" not in observed


def test_strata_teacher_requests_hub_json_validation(monkeypatch):
    observed = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            content = (
                '{"labels":[{"candidate_id":"candidate-123","relevance":'
                '{"relevance":{"0":0.0,"1":0.1,"2":0.9},'
                '"sufficient":{"false":0.1,"true":0.9},"rationale":"Direct evidence."}}]}'
            )
            return {"choices": [{"message": {"content": content}}]}

    def fake_post(url, json, timeout):
        observed.update(json)
        return Response()

    monkeypatch.setattr("synthetic_training.teacher_client.httpx.post", fake_post)
    result = HubTeacher("strata/inkling-2-mini-sq-10").complete_validated(
        "label_candidates", "Return JSON.", "Score candidate-123.", LabelBatch
    )
    assert result.labels[0].candidate_id == "candidate-123"
    assert observed["response_format"] == {"type": "json_object"}


def test_query_generation_resumes_by_completed_document_batch():
    class StubTeacher:
        def __init__(self):
            self.calls = []
            self.model_id = "local/stub"

        def complete_validated(self, purpose, system, prompt, schema, max_tokens):
            payload = json.loads(prompt.split("\n\n", 1)[1])
            doc_ids = [row["doc_id"] for row in payload["documents"]]
            self.calls.extend(doc_ids)
            return QueryBatch(documents=[
                DocumentQuestions(doc_id=doc_id, questions=[
                    ProposedQuestion(query=f"Como usar {doc_id}?", language="pt", style="direct", target_claim="uso registrado")
                ]) for doc_id in doc_ids
            ])

    docs = [
        Document(doc_id="document001", path="Projects/a.md", title="A", area="Projects", tags=(), created="", updated="", body="A", chunks=("A",)),
        Document(doc_id="document002", path="Projects/b.md", title="B", area="Projects", tags=(), created="", updated="", body="B", chunks=("B",)),
    ]
    teacher = StubTeacher()
    checkpoint = []
    first = generate_queries(docs[:1], teacher, batch_size=1, on_batch=lambda ids, rows: checkpoint.append((ids, rows)))
    completed = {doc_id for ids, _ in checkpoint for doc_id in ids}
    resumed = generate_queries(
        docs,
        teacher,
        batch_size=1,
        existing_queries=first,
        completed_doc_ids=completed,
        on_batch=lambda ids, rows: checkpoint.append((ids, rows)),
    )
    assert teacher.calls == ["document001", "document002"]
    assert len(resumed) == 2
    assert checkpoint[-1][0] == ["document002"]


def test_document_loader_uses_safe_technical_areas_and_existing_chunker(tmp_path):
    (tmp_path / "Projects").mkdir()
    (tmp_path / "Familia").mkdir()
    content = "---\ntags: [GPU, RAG]\ncreated: 2026-11-27\n---\n# CUDA setup\n\nUse CUDA for local training."
    (tmp_path / "Projects" / "technical.md").write_text(content, encoding="utf-8")
    (tmp_path / "Familia" / "private.md").write_text("# Private note\nNot a training source.", encoding="utf-8")
    docs = load_documents(tmp_path, areas={"Projects", "Familia"})
    assert len(docs) == 1
    assert docs[0].area == "Projects"
    assert docs[0].tags == ("GPU", "RAG")
    assert "Use CUDA" in docs[0].chunks[0]


def test_split_assignment_is_stable_and_pair_requires_same_document_group():
    assert split_for_document("Projects/a.md", 42) == split_for_document("Projects/a.md", 42)
    assert split_compatible({"source_path": "Projects/a.md", "candidate_path": "Projects/a.md"}, 42)


def test_validate_dataset_reads_one_json_object_per_line(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text(json.dumps(_example(), ensure_ascii=False) + "\n", encoding="utf-8")
    report = validate_file(path)
    assert report["valid"] is True
    assert report["examples"] == 1
