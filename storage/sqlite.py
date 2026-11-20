from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from domain.artifacts import Artifact
from domain.base import canonical_json, new_id, utcnow
from domain.events import Event
from domain.evidence import Claim, Evidence, Review
from domain.papers import PaperMetadata, ParsedRepresentation, SourceDocument
from domain.tasks import PolicyDecision, Resources, RunSpec, TaskResult, TaskSpec
from storage.blobs import FileBlobStore


class StoreError(ValueError):
    pass


class BudgetExceeded(StoreError):
    pass


class LeaseLost(StoreError):
    pass


WORKER_ID = new_id()


class SQLiteStore:
    """Short BEGIN IMMEDIATE transactions; independent connections are safe across threads.

    This store is deliberately separate from the legacy API registry. Objects are
    immutable snapshots; stale flags and task lifecycle are transactional metadata.
    """

    def __init__(self, path: Path | str, blobs: FileBlobStore, *, clock: Callable[[], float] | None = None,
                 max_concurrency: int = 6, provider_limits: dict[str, int] | None = None):
        import time

        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.blobs = blobs
        self.clock = clock or time.time
        if max_concurrency < 1:
            raise ValueError("Concurrency must be positive")
        self.max_concurrency = max_concurrency
        self.provider_limits = dict(provider_limits or {})
        if any(limit < 1 for limit in self.provider_limits.values()):
            raise ValueError("Provider concurrency must be positive")
        with self.transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > 3:
                raise StoreError("Database schema is newer than this runtime")
            if version == 0:
                script = (Path(__file__).parent / "migrations" / "001_initial.sql").read_text(encoding="utf-8")
                for statement in script.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute("PRAGMA user_version=1")
            if version < 2:
                script = (Path(__file__).parent / "migrations" / "002_bindings.sql").read_text(encoding="utf-8")
                for statement in script.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute("PRAGMA user_version=2")
            if version < 3:
                db.execute("ALTER TABLE attempts ADD COLUMN worker_id TEXT")
                db.execute("PRAGMA user_version=3")

    def recover_orphaned(self):
        """Only call after acquiring the exclusive application process lock."""
        with self.transaction() as db:
            db.execute("UPDATE attempts SET lease_until=0 WHERE status='running' AND (worker_id IS NULL OR worker_id<>?)",(WORKER_ID,))
        return self.recover_expired()

    def bind(self, key: str, payload: dict):
        with self.transaction() as db:
            db.execute("INSERT INTO bindings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
                       (key,canonical_json(payload)))

    def binding(self, key: str) -> dict | None:
        with self.transaction() as db:
            row = db.execute("SELECT payload FROM bindings WHERE key=?",(key,)).fetchone()
            return json.loads(row[0]) if row else None

    def bindings(self, prefix: str):
        with self.transaction() as db:
            return {r["key"]:json.loads(r["payload"]) for r in db.execute("SELECT * FROM bindings WHERE substr(key,1,?)=?",(len(prefix),prefix))}

    def find_cached(self, task: TaskSpec) -> str | None:
        with self.transaction() as db:
            run = self._run(db,task.run_id)
            for row in db.execute("SELECT ref,payload FROM objects WHERE kind='artifact' AND owner=? AND stale=0 ORDER BY rowid DESC",(run.owner_scope,)):
                artifact = Artifact.model_validate_json(row["payload"])
                if artifact.cache_key==task.cache_key and artifact.quality=="accepted" and artifact.input_refs==task.input_refs:
                    return row["ref"]
        return None

    def accept_artifact(self, ref: str) -> str:
        """Trusted acceptance service only; not exposed as an agent tool."""
        artifact = self.get_artifact(ref)
        accepted = artifact.model_copy(update={"artifact_id":new_id(),"quality":"accepted"})
        self.put_artifact(accepted)
        return accepted.ref

    def append_event(self, run_id, event_type, task_id=None, data=None):
        with self.transaction() as db:
            return self._event(db,run_id,event_type,task_id,data)

    def publish(self, artifact: Artifact, report_id: str, state: dict, *, partial=False):
        with self.transaction() as db:
            run = self._run(db,artifact.run_id)
            row = db.execute("SELECT status FROM runs WHERE id=?",(run.run_id,)).fetchone()
            if row[0]!="running" or (run.deadline and self.clock()>=run.deadline.timestamp()):
                raise StoreError("Run cannot publish after cancellation/deadline")
            self._put_artifact(db,artifact)
            manifest={"artifact_ref":artifact.ref,"run_id":run.run_id,"report_id":report_id,"state":state}
            db.execute("INSERT INTO bindings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
                       ("published:"+report_id,canonical_json(manifest)))
            db.execute("UPDATE runs SET status=? WHERE id=?",("partial" if partial else "completed",run.run_id))
            self._event(db,run.run_id,"run.published",data={"report_id":report_id,"partial":partial})

    def complete_chat(self, run_id, state, *, partial=False):
        with self.transaction() as db:
            run = self._run(db, run_id)
            row = db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()
            if row[0] != "running" or (run.deadline and self.clock() >= run.deadline.timestamp()):
                raise StoreError("Run cannot complete after cancellation/deadline")
            db.execute("INSERT INTO bindings VALUES(?,?)", ("chat:" + run_id, canonical_json(state)))
            db.execute("UPDATE runs SET status=? WHERE id=?", ("partial" if partial else "completed", run_id))
            self._event(db, run_id, "run.completed", data={"partial": True} if partial else None)

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _object(db, ref: str, owner: str | None = None, *, fresh=False):
        row = db.execute("SELECT * FROM objects WHERE ref=?", (ref,)).fetchone()
        if row is None:
            raise StoreError(f"Unknown reference: {ref}")
        if owner is not None and row["owner"] != owner:
            raise StoreError("Reference belongs to another owner")
        if fresh and row["stale"]:
            raise StoreError("STALE_DEPENDENCY")
        return row

    def _put_object(self, db, ref, kind, payload, owner="local", run_id=None, deps=()):
        encoded = canonical_json(payload)
        previous = db.execute("SELECT * FROM objects WHERE ref=?", (ref,)).fetchone()
        if previous:
            if (previous["payload"], previous["owner"], previous["kind"], previous["run_id"]) != (encoded, owner, kind, run_id):
                raise StoreError("Immutable object reference collision")
            return ref
        for dependency in deps:
            self._object(db, dependency, owner, fresh=True)
        db.execute("INSERT INTO objects(ref,kind,owner,run_id,payload) VALUES(?,?,?,?,?)",
                   (ref, kind, owner, run_id, encoded))
        db.executemany("INSERT OR IGNORE INTO dependencies VALUES(?,?)", [(dep, ref) for dep in deps])
        # Preserve snapshots while invalidating earlier versions and descendants.
        if ":v" in ref:
            prefix, version = ref.rsplit(":v", 1)
            if version.isdigit():
                for old in db.execute("SELECT ref FROM objects WHERE owner=?", (owner,)).fetchall():
                    old_prefix, _, old_version = old["ref"].rpartition(":v")
                    if old_prefix == prefix and old_version.isdigit():
                        if int(old_version) < int(version):
                            self._invalidate(db, old["ref"])
                        elif int(old_version) > int(version):
                            self._invalidate(db, ref)
        return ref

    @staticmethod
    def _invalidate(db, ref):
        db.execute("""WITH RECURSIVE affected(ref) AS (
            SELECT ? UNION SELECT d.downstream FROM dependencies d JOIN affected a ON d.upstream=a.ref
            ) UPDATE objects SET stale=1 WHERE ref IN (SELECT ref FROM affected)""", (ref,))

    def invalidate(self, ref: str):
        with self.transaction() as db:
            self._object(db, ref)
            self._invalidate(db, ref)

    def is_stale(self, ref: str) -> bool:
        with self.transaction() as db:
            return bool(self._object(db, ref)["stale"])

    def get_object(self, ref: str, *, owner_scope: str | None = None, require_fresh=False):
        with self.transaction() as db:
            return json.loads(self._object(db, ref, owner_scope, fresh=require_fresh)["payload"])

    def add_source(self, data: bytes, *, paper_id: str, source_type="pdf", source_id: str | None = None,
                   version=1, owner_scope="local", external_version: str | None = None,source_url=None) -> SourceDocument:
        blob = self.blobs.put(data)
        source = SourceDocument(source_id=source_id or new_id(), paper_id=paper_id, version=version,
                                source_type=source_type, content_hash=blob, blob_ref=blob,
                                external_version=external_version,source_url=source_url)
        with self.transaction() as db:
            prior=db.execute("SELECT payload FROM objects WHERE ref=? AND owner=?",(source.ref,owner_scope)).fetchone()
            if prior:
                previous=SourceDocument.model_validate_json(prior[0])
                if previous.content_hash==source.content_hash and previous.paper_id==source.paper_id:
                    return previous
            self._put_object(db, source.ref, "source", source, owner_scope)
        return source

    def put_metadata(self, metadata: PaperMetadata, *, owner_scope="local"):
        metadata = PaperMetadata.model_validate(metadata.model_dump())
        with self.transaction() as db:
            return self._put_object(db,metadata.ref,"metadata",metadata,owner_scope)

    def put_extraction(self, extraction: ParsedRepresentation, *, owner_scope="local") -> str:
        # Revalidate models even when a caller used model_copy(update=...).
        extraction = ParsedRepresentation.model_validate(extraction.model_dump())
        with self.transaction() as db:
            source = SourceDocument.model_validate_json(self._object(db, extraction.source_ref, owner_scope, fresh=True)["payload"])
            if source.content_hash != extraction.source_hash:
                raise StoreError("Extraction source hash mismatch")
            return self._put_object(db, extraction.ref, "extraction", extraction, owner_scope, deps=(source.ref,))

    def put_evidence(self, evidence: Evidence, *, owner_scope="local") -> str:
        evidence = Evidence.model_validate(evidence.model_dump())
        with self.transaction() as db:
            source = SourceDocument.model_validate_json(self._object(db, evidence.source_ref, owner_scope, fresh=True)["payload"])
            parsed = ParsedRepresentation.model_validate_json(self._object(db, evidence.extraction_ref, owner_scope, fresh=True)["payload"])
            if (source.paper_id != evidence.paper_id or source.content_hash != evidence.source_hash
                    or parsed.source_ref != source.ref or parsed.source_hash != source.content_hash):
                raise StoreError("Evidence belongs to another source/paper/version")
            section = evidence.locator.section_id
            if section is not None and section not in parsed.sections:
                raise StoreError("Unknown evidence section")
            corpus = parsed.sections.get(section, "") if section else "\n".join(parsed.sections.values())
            if evidence.locator.page is not None:
                if evidence.locator.page not in parsed.pages:
                    raise StoreError("Unknown evidence page; do not invent locators")
                corpus = parsed.pages[evidence.locator.page]
            if evidence.table is not None:
                table = parsed.tables.get(evidence.locator.table_id or "")
                if table != evidence.table.model_dump(mode="json"):
                    raise StoreError("Table evidence must preserve parsed context")
                if evidence.locator.row is not None and evidence.locator.row >= len(evidence.table.rows):
                    raise StoreError("Unknown table row")
                if evidence.locator.column is not None and evidence.locator.column >= len(evidence.table.headers):
                    raise StoreError("Unknown table column")
                corpus += "\n" + "\n".join(" | ".join(row) for row in evidence.table.rows)
            elif evidence.locator.table_id is not None or evidence.locator.row is not None or evidence.locator.column is not None:
                raise StoreError("Table locator requires table context")
            if evidence.exact_excerpt and evidence.exact_excerpt not in corpus:
                raise StoreError("Evidence excerpt not found in source representation")
            return self._put_object(db, evidence.ref, "evidence", evidence, owner_scope,
                                    deps=(source.ref, parsed.ref))

    def put_claim(self, claim: Claim, *, owner_scope="local") -> str:
        with self.transaction() as db:
            for ref in claim.evidence_refs:
                evidence = Evidence.model_validate_json(self._object(db, ref, owner_scope, fresh=True)["payload"])
                if evidence.paper_id not in claim.paper_ids:
                    raise StoreError("Claim evidence references another paper")
            return self._put_object(db, claim.ref, "claim", claim, owner_scope,
                                    deps=(*claim.evidence_refs, *claim.derived_from))

    def put_review(self, review: Review, *, owner_scope="local") -> str:
        review = Review.model_validate(review.model_dump())
        with self.transaction() as db:
            claim = Claim.model_validate_json(self._object(db, review.claim_ref, owner_scope, fresh=True)["payload"])
            if claim.content_hash != review.claim_hash or not set(review.evidence_refs) <= set(claim.evidence_refs):
                raise StoreError("Review does not match claim/evidence snapshot")
            return self._put_object(db, review.ref, "review", review, owner_scope,
                                    deps=(claim.ref, *review.evidence_refs))

    def put_artifact(self, artifact: Artifact) -> str:
        with self.transaction() as db:
            return self._put_artifact(db, artifact)

    def _put_artifact(self, db, artifact: Artifact):
        run = self._run(db, artifact.run_id)
        if run.owner_scope != artifact.owner_scope:
            raise StoreError("Artifact owner/run mismatch")
        return self._put_object(db, artifact.ref, "artifact", artifact, artifact.owner_scope,
                                artifact.run_id, artifact.input_refs)

    def get_artifact(self, ref, *, owner_scope=None) -> Artifact:
        return Artifact.model_validate(self.get_object(ref, owner_scope=owner_scope))

    def create_run(self, run: RunSpec):
        with self.transaction() as db:
            db.execute("INSERT INTO runs VALUES(?,?,?,?)", (run.run_id, canonical_json(run), "running", canonical_json(Resources())))
            self._event(db, run.run_id, "run.started")

    @staticmethod
    def _run(db, run_id) -> RunSpec:
        row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise StoreError("Unknown run")
        return RunSpec.model_validate_json(row["spec"])

    def run_status(self, run_id):
        with self.transaction() as db:
            self._run(db, run_id)
            return db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()[0]

    def get_run(self, run_id):
        with self.transaction() as db:
            return self._run(db, run_id)

    def attempt_count(self, task_id):
        with self.transaction() as db:
            return db.execute("SELECT COUNT(*) FROM attempts WHERE task_id=?",(task_id,)).fetchone()[0]

    def result(self, task_id):
        with self.transaction() as db:
            row = db.execute("SELECT result FROM tasks WHERE id=?",(task_id,)).fetchone()
            return TaskResult.model_validate_json(row[0]) if row and row[0] else None

    def reuse_valid(self, task):
        if not task.facts.reuse_ref:
            return False
        try:
            with self.transaction() as db:
                run = self._run(db,task.run_id)
                obj = self._object(db,task.facts.reuse_ref,run.owner_scope,fresh=True)
                if obj["kind"] != "artifact":
                    return False
                artifact = Artifact.model_validate_json(obj["payload"])
                return artifact.quality == "accepted" and artifact.input_refs == task.input_refs and artifact.cache_key == task.cache_key
        except StoreError:
            return False

    def block_task(self, task_id):
        with self.transaction() as db:
            task = self._get_task(db,task_id)
            db.execute("UPDATE tasks SET status='blocked' WHERE id=? AND status IN ('pending','ready','retry_wait')",(task_id,))
            self._event(db,task.run_id,"task.blocked",task_id)

    def latest_task_checkpoint(self, task_id):
        with self.transaction() as db:
            row = db.execute("SELECT c.payload FROM checkpoints c JOIN attempts a ON c.attempt_id=a.id WHERE c.task_id=? ORDER BY a.number DESC LIMIT 1",(task_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def add_task(self, task: TaskSpec) -> str:
        with self.transaction() as db:
            run = self._run(db, task.run_id)
            if db.execute("SELECT status FROM runs WHERE id=?", (task.run_id,)).fetchone()[0] != "running":
                raise StoreError("Run is terminal")
            existing = db.execute("SELECT * FROM tasks WHERE run_id=? AND idem=?", (task.run_id, task.idempotency_key)).fetchone()
            if existing:
                original = TaskSpec.model_validate_json(existing["spec"])
                if original.model_dump(exclude={"task_id"}) != task.model_dump(exclude={"task_id"}):
                    raise StoreError("Idempotency key reused for different task")
                return original.task_id
            for dependency in task.dependency_ids:
                dep = db.execute("SELECT run_id FROM tasks WHERE id=?", (dependency,)).fetchone()
                if dep is None or dep[0] != task.run_id:
                    raise StoreError("Dependency must already exist in the same run (DAG order)")
            for ref in task.input_refs:
                self._object(db, ref, run.owner_scope, fresh=True)
            if task.repair_of:
                parent = self._get_task(db, task.repair_of)
                if parent.run_id != task.run_id or not set(task.claim_lineage_ids) <= set(parent.claim_lineage_ids):
                    raise StoreError("Repair must keep parent claim lineage")
                previous = [TaskSpec.model_validate_json(row[0]) for row in db.execute("SELECT spec FROM tasks WHERE run_id=?", (task.run_id,))]
                for lineage in task.claim_lineage_ids:
                    count = sum(bool(t.repair_of) and lineage in t.claim_lineage_ids for t in previous)
                    cap = min([task.max_repairs, parent.max_repairs] + [t.max_repairs for t in previous if lineage in t.claim_lineage_ids])
                    if count >= cap:
                        raise StoreError("Repair lineage budget exhausted")
            db.execute("INSERT INTO tasks(id,run_id,idem,spec) VALUES(?,?,?,?)",
                       (task.task_id, task.run_id, task.idempotency_key, canonical_json(task)))
            self._event(db, task.run_id, "task.queued", task.task_id)
            return task.task_id

    @staticmethod
    def _get_task(db, task_id) -> TaskSpec:
        row = db.execute("SELECT spec FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise StoreError("Unknown task")
        return TaskSpec.model_validate_json(row[0])

    def get_task(self, task_id):
        with self.transaction() as db:
            return self._get_task(db, task_id)

    def task_status(self, task_id):
        with self.transaction() as db:
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise StoreError("Unknown task")
            return row[0]

    def tasks(self, run_id):
        with self.transaction() as db:
            return [dict(r) for r in db.execute("SELECT * FROM tasks WHERE run_id=? ORDER BY rowid", (run_id,))]

    @staticmethod
    def _event(db, run_id, event_type, task_id=None, data=None):
        seq = db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        event = Event(run_id=run_id, seq=seq, type=event_type, task_id=task_id, data=data or {})
        db.execute("INSERT INTO events VALUES(?,?,?)", (run_id, seq, canonical_json(event)))
        return event

    def events(self, run_id, after=0):
        with self.transaction() as db:
            return [Event.model_validate_json(r[0]) for r in db.execute(
                "SELECT payload FROM events WHERE run_id=? AND seq>? ORDER BY seq", (run_id, after))]

    @staticmethod
    def _reserved(db, run_id):
        total = Resources()
        for row in db.execute("SELECT a.reserved FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE t.run_id=? AND a.status IN ('running','unknown')", (run_id,)):
            total = total.plus(Resources.model_validate_json(row[0]))
        return total

    def budget(self, run_id):
        with self.transaction() as db:
            run = self._run(db, run_id)
            spent = Resources.model_validate_json(db.execute("SELECT spent FROM runs WHERE id=?", (run_id,)).fetchone()[0])
            return {"limit": run.budget, "spent": spent, "reserved": self._reserved(db, run_id)}

    def claim_attempt(self, task_id, decision: PolicyDecision, *, lease_seconds=60):
        if lease_seconds <= 0:
            raise ValueError("Lease must be positive")
        with self.transaction() as db:
            task = self._get_task(db, task_id)
            run = self._run(db, task.run_id)
            state = db.execute("SELECT * FROM runs WHERE id=?", (task.run_id,)).fetchone()
            row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if decision.task_id != task_id or decision.disposition != "execute" or decision.mode is None:
                raise StoreError("Invalid execution decision")
            if state["status"] != "running" or (run.deadline and self.clock() >= run.deadline.timestamp()):
                raise StoreError("Run cancelled or deadline exceeded")
            if row["status"] not in {"pending", "ready", "retry_wait"}:
                raise StoreError("Task is not dispatchable")
            for dep in task.dependency_ids:
                status = db.execute("SELECT status FROM tasks WHERE id=?", (dep,)).fetchone()[0]
                if status != "completed" and not (status == "partial" and task.allow_partial_dependencies):
                    raise StoreError("Dependencies not accepted")
            for ref in task.input_refs:
                self._object(db, ref, run.owner_scope, fresh=True)
            count = db.execute("SELECT COUNT(*) FROM attempts WHERE task_id=?", (task_id,)).fetchone()[0]
            if count >= task.max_attempts:
                raise StoreError("Attempts exhausted")
            active = db.execute("SELECT COUNT(*) FROM attempts WHERE status='running'").fetchone()[0]
            run_active = db.execute("SELECT COUNT(*) FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE t.run_id=? AND a.status='running'", (task.run_id,)).fetchone()[0]
            if active >= self.max_concurrency or run_active >= run.provider_concurrency:
                raise StoreError("Concurrency limit")
            provider_active = sum(TaskSpec.model_validate_json(r[0]).provider_id == task.provider_id for r in db.execute(
                "SELECT t.spec FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE a.status='running'"))
            if provider_active >= self.provider_limits.get(task.provider_id,self.max_concurrency):
                raise StoreError("Provider concurrency limit")
            spent = Resources.model_validate_json(state["spent"])
            if not spent.plus(self._reserved(db, task.run_id)).plus(task.attempt_budget).fits(run.budget):
                raise BudgetExceeded("BUDGET_EXHAUSTED")
            attempt = new_id()
            db.execute("INSERT INTO attempts(id,task_id,number,mode,decision,lease_until,status,reserved,worker_id) VALUES(?,?,?,?,?,?,?,?,?)",
                       (attempt, task_id, count + 1, decision.mode.value, canonical_json(decision), self.clock()+lease_seconds,
                        "running", canonical_json(task.attempt_budget),WORKER_ID))
            db.execute("UPDATE tasks SET status='running' WHERE id=?", (task_id,))
            self._event(db, task.run_id, "policy.selected", task_id, decision.model_dump(mode="json"))
            self._event(db, task.run_id, "task.started", task_id, {"attempt_id": attempt})
            return attempt

    def heartbeat(self, attempt_id, *, lease_seconds=60):
        with self.transaction() as db:
            self._lease(db, attempt_id)
            if lease_seconds <= 0:
                raise ValueError("Lease must be positive")
            db.execute("UPDATE attempts SET lease_until=? WHERE id=?", (self.clock()+lease_seconds, attempt_id))

    def _lease(self, db, attempt_id):
        row = db.execute("SELECT * FROM attempts WHERE id=?", (attempt_id,)).fetchone()
        if row is None or row["status"] != "running" or row["lease_until"] <= self.clock():
            raise LeaseLost("Attempt lease is stale")
        return row

    def guard(self, task_id, attempt_id):
        with self.transaction() as db:
            attempt = self._lease(db, attempt_id)
            if attempt["task_id"] != task_id:
                raise LeaseLost("Attempt belongs to another task")
            task = self._get_task(db, task_id)
            run = self._run(db, task.run_id)
            if db.execute("SELECT status FROM runs WHERE id=?", (task.run_id,)).fetchone()[0] != "running":
                raise StoreError("CANCELLED")
            if run.deadline and self.clock() >= run.deadline.timestamp():
                raise StoreError("DEADLINE_EXCEEDED")

    def commit_result(self, result: TaskResult, *, artifacts: tuple[Artifact, ...] = (), retryable=False):
        with self.transaction() as db:
            task = self._get_task(db, result.task_id)
            run = self._run(db, task.run_id)
            previous = db.execute("SELECT result FROM tasks WHERE id=?", (task.task_id,)).fetchone()[0]
            if previous and previous == canonical_json(result):
                return False  # exactly one durable commit for this result
            attempt = self._lease(db, result.attempt_id)
            if attempt["task_id"] != task.task_id:
                raise LeaseLost("Attempt/task mismatch")
            running = db.execute("SELECT status FROM runs WHERE id=?", (task.run_id,)).fetchone()[0] == "running"
            deadline_hit = run.deadline is not None and self.clock() >= run.deadline.timestamp()
            if not running or deadline_hit:
                # Account late usage, but never publish a late successful result.
                artifacts = ()
                result = result.model_copy(update={"status": "cancelled" if not running else "failed",
                                                   "artifact_refs": (), "error_code": "CANCELLED" if not running else "DEADLINE_EXCEEDED"})
            for ref in task.input_refs:
                if result.status in {"completed", "partial"}:
                    self._object(db, ref, run.owner_scope, fresh=True)
            for artifact in artifacts:
                if (artifact.run_id != task.run_id or artifact.producer_task_id != task.task_id
                        or artifact.producer_attempt_id != result.attempt_id):
                    raise StoreError("Artifact producer mismatch")
                self._put_artifact(db, artifact)
            for ref in result.artifact_refs:
                self._object(db, ref, run.owner_scope, fresh=True)
            reserved = Resources.model_validate_json(attempt["reserved"])
            spent = Resources.model_validate_json(db.execute("SELECT spent FROM runs WHERE id=?", (task.run_id,)).fetchone()[0])
            db.execute("UPDATE runs SET spent=? WHERE id=?", (canonical_json(spent.plus(result.usage)), task.run_id))
            # Unknown usage retains the unused portion of the reservation.
            remaining = Resources(**{k: max(0, getattr(reserved,k)-getattr(result.usage,k)) for k in Resources.model_fields})
            db.execute("UPDATE attempts SET status=?,reserved=?,usage=?,usage_unknown=? WHERE id=?",
                       ("unknown" if result.usage_unknown else "settled", canonical_json(remaining), canonical_json(result.usage),
                        int(result.usage_unknown), result.attempt_id))
            retry = retryable and result.status == "failed" and attempt["number"] < task.max_attempts and running and not deadline_hit
            status = "retry_wait" if retry else result.status
            db.execute("UPDATE tasks SET status=?,result=? WHERE id=?", (status, canonical_json(result), task.task_id))
            self._event(db, task.run_id, f"task.{status}", task.task_id, {"attempt_id": result.attempt_id, "error_code": result.error_code})
            if not result.usage.fits(reserved):
                db.execute("UPDATE runs SET status='failed' WHERE id=? AND status='running'", (task.run_id,))
                self._event(db, task.run_id, "budget.exceeded", task.task_id)
            return True

    def record_disposition(self, task_id, decision: PolicyDecision):
        with self.transaction() as db:
            task = self._get_task(db, task_id)
            run = self._run(db, task.run_id)
            if decision.disposition == "execute" or decision.task_id != task_id:
                raise StoreError("Expected non-execution disposition")
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row[0] not in {"pending", "ready", "retry_wait"}:
                raise StoreError("Task no longer dispatchable")
            refs = ()
            status = {"reuse":"completed", "defer":"pending", "partial":"partial", "fail":"failed"}[decision.disposition]
            if decision.disposition == "reuse":
                ref = task.facts.reuse_ref
                obj = self._object(db, ref, run.owner_scope, fresh=True)
                artifact = Artifact.model_validate_json(obj["payload"])
                if artifact.quality != "accepted" or artifact.input_refs != task.input_refs or artifact.cache_key != task.cache_key:
                    raise StoreError("Reuse requires accepted artifact and identical versioned inputs")
                refs = (ref,)
            result = TaskResult(task_id=task_id, attempt_id="policy", status="completed" if status=="pending" else status,
                                artifact_refs=refs, gaps=decision.reason_codes)
            db.execute("UPDATE tasks SET status=?,result=? WHERE id=?", (status, canonical_json(result), task_id))
            self._event(db, task.run_id, "policy.selected", task_id, decision.model_dump(mode="json"))

    def cancel_run(self, run_id):
        with self.transaction() as db:
            self._run(db, run_id)
            status = db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()[0]
            if status != "running":
                return
            db.execute("UPDATE runs SET status='cancelled' WHERE id=?", (run_id,))
            db.execute("UPDATE tasks SET status='cancelled' WHERE run_id=? AND status IN ('pending','ready','retry_wait')", (run_id,))
            self._event(db, run_id, "run.cancelled")

    def recover_expired(self):
        with self.transaction() as db:
            rows = db.execute("SELECT * FROM attempts WHERE status='running' AND lease_until<=?", (self.clock(),)).fetchall()
            for row in rows:
                task = self._get_task(db, row["task_id"])
                # Call may have left the process. Keep reservation unknown until reconciled.
                db.execute("UPDATE attempts SET status='unknown',usage_unknown=1 WHERE id=?", (row["id"],))
                run_status = db.execute("SELECT status FROM runs WHERE id=?", (task.run_id,)).fetchone()[0]
                status = "cancelled" if run_status != "running" else ("retry_wait" if row["number"] < task.max_attempts else "failed")
                db.execute("UPDATE tasks SET status=? WHERE id=?", (status, task.task_id))
                self._event(db, task.run_id, "attempt.expired", task.task_id, {"attempt_id": row["id"]})
            return len(rows)

    def reconcile_unknown(self, attempt_id, actual: Resources):
        with self.transaction() as db:
            attempt = db.execute("SELECT * FROM attempts WHERE id=?", (attempt_id,)).fetchone()
            if attempt is None or attempt["status"] != "unknown":
                raise StoreError("Attempt is not awaiting reconciliation")
            prior = Resources.model_validate_json(attempt["usage"]) if attempt["usage"] else Resources()
            if any(getattr(actual,k) < getattr(prior,k) for k in Resources.model_fields):
                raise StoreError("Reconciliation cannot erase measured usage")
            delta = Resources(**{k:getattr(actual,k)-getattr(prior,k) for k in Resources.model_fields})
            task = self._get_task(db, attempt["task_id"])
            spent = Resources.model_validate_json(db.execute("SELECT spent FROM runs WHERE id=?", (task.run_id,)).fetchone()[0])
            db.execute("UPDATE runs SET spent=? WHERE id=?", (canonical_json(spent.plus(delta)), task.run_id))
            db.execute("UPDATE attempts SET status='settled',usage=?,usage_unknown=0,reserved=? WHERE id=?",
                       (canonical_json(actual), canonical_json(Resources()), attempt_id))
            run = self._run(db,task.run_id)
            if not spent.plus(delta).plus(self._reserved(db,task.run_id)).fits(run.budget):
                db.execute("UPDATE runs SET status='failed' WHERE id=? AND status='running'",(task.run_id,))
                self._event(db,task.run_id,"budget.exceeded",task.task_id)
            self._event(db, task.run_id, "budget.reconciled", task.task_id)

    def save_checkpoint(self, task_id, attempt_id, state):
        with self.transaction() as db:
            attempt = self._lease(db, attempt_id)
            if attempt["task_id"] != task_id:
                raise LeaseLost("Checkpoint belongs to another task")
            db.execute("INSERT INTO checkpoints VALUES(?,?,?) ON CONFLICT(task_id,attempt_id) DO UPDATE SET payload=excluded.payload",
                       (task_id, attempt_id, canonical_json(state)))

    def load_checkpoint(self, task_id, attempt_id):
        with self.transaction() as db:
            row = db.execute("SELECT payload FROM checkpoints WHERE task_id=? AND attempt_id=?", (task_id,attempt_id)).fetchone()
            return json.loads(row[0]) if row else None
