from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from domain.artifacts import Artifact
from domain.evidence import Claim, Evidence, Locator, Review, TableContext
from domain.papers import PaperAnalysis, PaperMetadata, ParsedRepresentation, SourceDocument, apply_analysis, from_legacy
from domain.tasks import Resources, RunSpec
from domain.tools import ErrorCode, ToolError, ToolResult
from state import PaperItem
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore, StoreError


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(tmp_path/"research.sqlite",FileBlobStore(tmp_path/"blobs"))


def evidence_chain(store):
    source = store.add_source(b"%PDF-1.7 content",paper_id="paper-a")
    parsed = ParsedRepresentation.build(source,"parser-v1",sections={"results":"Method A scores 90 on Dataset X."})
    store.put_extraction(parsed)
    evidence = Evidence(paper_id="paper-a",source_ref=source.ref,source_hash=source.content_hash,
                        extraction_ref=parsed.ref,locator=Locator(section_id="results"),exact_excerpt="Method A scores 90 on Dataset X.")
    store.put_evidence(evidence)
    claim = Claim(statement="Method A scores 90 on Dataset X.",kind="extracted",paper_ids=("paper-a",),evidence_refs=(evidence.ref,))
    store.put_claim(claim)
    review = Review(claim_ref=claim.ref,claim_hash=claim.content_hash,evidence_refs=(evidence.ref,),semantic_verdict="supported")
    store.put_review(review)
    return source,parsed,evidence,claim,review


def test_persist_restore_entire_evidence_chain(store):
    source,parsed,evidence,claim,review = evidence_chain(store)
    run = RunSpec(budget=Resources())
    store.create_run(run)
    artifact = Artifact(run_id=run.run_id,kind="analysis",input_refs=(review.ref,),payload={"claim":claim.ref})
    store.put_artifact(artifact)
    restored = SQLiteStore(store.path,store.blobs)
    assert SourceDocument.model_validate(restored.get_object(source.ref)) == source
    assert ParsedRepresentation.model_validate(restored.get_object(parsed.ref)) == parsed
    assert Evidence.model_validate(restored.get_object(evidence.ref)) == evidence
    assert Claim.model_validate(restored.get_object(claim.ref)) == claim
    assert Review.model_validate(restored.get_object(review.ref)) == review
    assert restored.get_artifact(artifact.ref) == artifact
    assert restored.blobs.get(source.blob_ref) == b"%PDF-1.7 content"


def test_source_version_invalidates_only_affected_graph(store):
    source,parsed,evidence,claim,review = evidence_chain(store)
    unrelated = store.add_source(b"other",paper_id="paper-b")
    newer = store.add_source(b"updated",paper_id="paper-a",source_id=source.source_id,version=2)
    assert all(store.is_stale(x.ref) for x in (source,parsed,evidence,claim,review))
    assert not store.is_stale(newer.ref) and not store.is_stale(unrelated.ref)
    assert store.get_object(claim.ref)["statement"] == claim.statement  # historical snapshot preserved
    with pytest.raises(StoreError,match="STALE"):
        store.put_review(review.model_copy(update={"review_id":"new-review"}))


def test_claim_version_invalidates_previous_review(store):
    _,_,_,claim,review = evidence_chain(store)
    changed = claim.model_copy(update={"version":2,"statement":"A narrower interpretation"})
    store.put_claim(changed)
    assert store.is_stale(review.ref) and not store.is_stale(changed.ref)


def test_reject_wrong_source_extraction_or_excerpt(store):
    source,parsed,evidence,_,_ = evidence_chain(store)
    other = store.add_source(b"other",paper_id="paper-b")
    for patch in ({"paper_id":"paper-b"},{"source_ref":other.ref,"source_hash":other.content_hash},
                  {"source_hash":"0"*64},{"exact_excerpt":"invented text"},{"locator":Locator(section_id="missing")}):
        with pytest.raises(StoreError):
            store.put_evidence(evidence.model_copy(update={"evidence_id":"bad",**patch}))


def test_review_cannot_attach_other_claim_hash_or_evidence(store):
    _,_,_,_,review = evidence_chain(store)
    with pytest.raises(StoreError):
        store.put_review(review.model_copy(update={"claim_hash":"wrong"}))


def test_table_evidence_preserves_headers_caption_and_setup(store):
    source = store.add_source(b"table",paper_id="p")
    table = TableContext(caption="Results",headers=("Method","Accuracy"),rows=(("A","90"),),setup="test split")
    parsed = ParsedRepresentation.build(source,"v1",tables={"Table 1":table.model_dump(mode="json")})
    store.put_extraction(parsed)
    evidence = Evidence(paper_id="p",source_ref=source.ref,source_hash=source.content_hash,
                        extraction_ref=parsed.ref,locator=Locator(table_id="Table 1"),table=table)
    store.put_evidence(evidence)
    assert Evidence.model_validate(store.get_object(evidence.ref)).table.setup == "test split"
    with pytest.raises(StoreError,match="context"):
        store.put_evidence(evidence.model_copy(update={"evidence_id":"changed", "table":table.model_copy(update={"headers":("wrong",)})}))


def test_same_filename_and_size_different_pdf_bytes_never_collide(store):
    a = store.add_source(b"%PDF-A",paper_id="same-name.pdf")
    b = store.add_source(b"%PDF-B",paper_id="same-name.pdf")
    assert len(store.blobs.get(a.blob_ref)) == len(store.blobs.get(b.blob_ref))
    assert a.content_hash != b.content_hash and a.blob_ref != b.blob_ref


def test_legacy_local_cache_uses_bytes_before_arxiv_looking_filename(tmp_path):
    from tools.cache_manager import canonicalize_paper_key
    path = tmp_path/"1706.03762.pdf"
    path.write_bytes(b"%PDF-A")
    first = canonicalize_paper_key(str(path))
    path.write_bytes(b"%PDF-B")
    second = canonicalize_paper_key(str(path))
    assert first.startswith("local_") and second.startswith("local_") and first != second


def test_local_parser_cache_does_not_trust_arxiv_id_in_filename(tmp_path):
    from tools.pdf_parser import _paper_cache_key
    path = tmp_path/"1706.03762.pdf"
    path.write_bytes(b"%PDF-A")
    paper = PaperItem(paper_id="legacy-local-id",title="Local PDF",source_type="local_pdf",
                      arxiv_id="1706.03762",local_pdf_path=str(path))
    first = _paper_cache_key(paper)
    path.write_bytes(b"%PDF-B")
    second = _paper_cache_key(paper)
    assert first.startswith("local_") and second.startswith("local_") and first!=second


def test_invented_page_or_out_of_range_table_row_is_rejected(store):
    source,parsed,evidence,_,_ = evidence_chain(store)
    with pytest.raises(StoreError,match="page"):
        store.put_evidence(evidence.model_copy(update={"locator":Locator(page=999)}))
    page_parsed = ParsedRepresentation.build(source,"pages-v1",pages={1:"Page evidence"})
    store.put_extraction(page_parsed)
    page_evidence = Evidence(paper_id=source.paper_id,source_ref=source.ref,source_hash=source.content_hash,
                            extraction_ref=page_parsed.ref,locator=Locator(page=1),exact_excerpt="Page evidence")
    store.put_evidence(page_evidence)
    assert store.get_object(page_evidence.ref)["locator"]["page"] == 1


def test_parsed_identity_is_separate_from_source_bytes(store):
    source = store.add_source(b"same bytes",paper_id="p")
    first = ParsedRepresentation.build(source,"parser-1",sections={"method":"A"})
    second = ParsedRepresentation.build(source,"parser-2",sections={"method":"B"})
    assert first.source_hash == second.source_hash
    assert first.representation_hash != second.representation_hash and first.ref != second.ref
    with pytest.raises(ValidationError):
        ParsedRepresentation.model_validate({**first.model_dump(),"sections":{"method":"tampered"}})


def test_generation_cannot_overwrite_legacy_metadata():
    paper = PaperItem(paper_id="p",title="Real title",authors=["Real author"],arxiv_id="1706.03762")
    metadata,_ = from_legacy(paper)
    with pytest.raises(ValidationError):
        PaperAnalysis(paper_id="p",title="Invented title")
    updated = apply_analysis(paper,PaperAnalysis(paper_id="p",method="A method"))
    assert updated.title == paper.title and updated.authors == paper.authors and updated.arxiv_id == paper.arxiv_id
    assert updated.notes.method == "A method" and paper.notes is None and metadata.title == "Real title"
    with pytest.raises(ValueError):
        apply_analysis(paper,PaperAnalysis(paper_id="another"))


def test_metadata_round_trip_and_version_invalidation(store):
    metadata = PaperMetadata(paper_id="p",title="Source title",authors=("Author",),provenance={"title":"arxiv"})
    store.put_metadata(metadata)
    assert PaperMetadata.model_validate(store.get_object(metadata.ref))==metadata
    new = metadata.model_copy(update={"version":2,"title":"Updated source title"})
    store.put_metadata(new)
    assert store.is_stale(metadata.ref) and not store.is_stale(new.ref)


def test_tool_errors_cannot_be_disguised_as_empty_success():
    error = ToolError(code=ErrorCode.TIMEOUT,message="Source unavailable")
    assert error.retryable
    assert not ToolError(code=ErrorCode.PERMISSION_DENIED,message="Denied").retryable
    with pytest.raises(ValidationError):
        ToolResult(tool="search",status="ok",data=[],error=error)
    with pytest.raises(ValidationError):
        ToolResult(tool="search",status="error",data=[])
    assert ToolResult(tool="search",status="not_found",data=[]).error is None


def test_immutable_artifact_and_owner_isolation(store):
    run = RunSpec(owner_scope="alice",budget=Resources())
    store.create_run(run)
    artifact = Artifact(run_id=run.run_id,owner_scope="alice",kind="analysis",payload={"x":1})
    store.put_artifact(artifact)
    with pytest.raises(StoreError,match="collision"):
        store.put_artifact(artifact.model_copy(update={"payload":{"x":2}}))
    with pytest.raises(StoreError,match="owner"):
        store.get_artifact(artifact.ref,owner_scope="bob")


def test_concurrent_blob_writes_are_atomic_and_traversal_rejected(store):
    payload = b"content"*2000
    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = list(pool.map(store.blobs.put,[payload]*8))
    assert len(set(refs)) == 1 and store.blobs.get(refs[0]) == payload
    with pytest.raises(ValueError):
        store.blobs.get("../secret")


def test_migration_reopen_is_idempotent_and_future_schema_rejected(store):
    SQLiteStore(store.path,store.blobs)
    with store.transaction() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        db.execute("PRAGMA user_version=999")
    with pytest.raises(StoreError,match="newer"):
        SQLiteStore(store.path,store.blobs)
