CREATE TABLE runs (id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, spent TEXT NOT NULL);
CREATE TABLE objects (ref TEXT PRIMARY KEY, kind TEXT NOT NULL, owner TEXT NOT NULL,
    run_id TEXT, payload TEXT NOT NULL, stale INTEGER NOT NULL DEFAULT 0);
CREATE TABLE dependencies (upstream TEXT NOT NULL REFERENCES objects(ref),
    downstream TEXT NOT NULL REFERENCES objects(ref), PRIMARY KEY(upstream, downstream));
CREATE TABLE tasks (id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
    idem TEXT NOT NULL, spec TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    result TEXT, UNIQUE(run_id, idem));
CREATE TABLE attempts (id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id),
    number INTEGER NOT NULL, mode TEXT NOT NULL, decision TEXT NOT NULL,
    lease_until REAL NOT NULL, status TEXT NOT NULL, reserved TEXT NOT NULL,
    usage TEXT, usage_unknown INTEGER NOT NULL DEFAULT 0, UNIQUE(task_id, number));
CREATE TABLE events (run_id TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY(run_id, seq));
CREATE TABLE checkpoints (task_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY(task_id, attempt_id));
CREATE TABLE graph_checkpoints (thread_id TEXT NOT NULL, ns TEXT NOT NULL, id TEXT NOT NULL,
    parent_id TEXT, checkpoint BLOB NOT NULL, checkpoint_type TEXT NOT NULL,
    metadata BLOB NOT NULL, metadata_type TEXT NOT NULL, PRIMARY KEY(thread_id, ns, id));
CREATE TABLE graph_writes (thread_id TEXT NOT NULL, ns TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL, idx INTEGER NOT NULL, channel TEXT NOT NULL, value BLOB NOT NULL,
    value_type TEXT NOT NULL, task_path TEXT NOT NULL, PRIMARY KEY(thread_id, ns, checkpoint_id, task_id, idx));
