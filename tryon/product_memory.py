"""Retain product regressions locally, without retaining requests or portraits.

A recheck is a new projection on the next valid input for the same PID. It
cannot establish that a prior wearer's fit or identity would now pass.
"""
import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path


# Only known product checks may leave the request. Never persist exception
# messages or turn a personal fit, identity or pose failure into a PID fault.
PRODUCT_CHECKS = {
    "The rim is too faint to verify.": "rim_density",
    "Unexpected changes around the rim.": "rim_fidelity",
    "Side arm did not connect to the rim.": "hinge",
    "The frame outline appears disconnected.": "outline",
}


def source_digest(frame):
    """Key the in-memory asset cache by file content. Persist only incident evidence."""
    digest = hashlib.sha256()
    try:
        for file in (frame.front, frame.temple, *frame.alternatives):
            if file is None:
                digest.update(b"-")
            else:
                with file.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
    except OSError:
        return None
    return digest.hexdigest()


class ProductMemory:
    limit = 256

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS products (
                    pid TEXT UNIQUE NOT NULL, fault TEXT NOT NULL, digest TEXT,
                    pending INTEGER NOT NULL, failures INTEGER NOT NULL,
                    rechecks INTEGER NOT NULL, recovered INTEGER NOT NULL
                )""")
        except (OSError, sqlite3.Error):
            # An unavailable optional store should not prevent a live try-on.
            # Stay on fresh extraction until restart, and report the outage.
            self.path = None

    def _connect(self):
        # Engine and loopback diagnostics may run on different threads.
        if self.path is None:
            raise sqlite3.OperationalError("Product history unavailable")
        return sqlite3.connect(self.path, timeout=.05)

    def summary(self):
        """Counters cover retained products, not shoppers or lifetime traffic."""
        try:
            with closing(self._connect()) as db:
                rows = db.execute("""SELECT pid,pending,failures,rechecks,recovered
                                     FROM products ORDER BY pid""").fetchall()
        except sqlite3.Error:
            return dict(available=False, limit=self.limit, tracked_products=None,
                        failures=None, rechecks=None, recovered=None, pending_pids=[])
        return dict(available=True, limit=self.limit, tracked_products=len(rows),
                    pending_pids=[pid for pid,pending,*_ in rows if pending],
                    failures=sum(r[2] for r in rows), rechecks=sum(r[3] for r in rows),
                    recovered=sum(r[4] for r in rows))

    def route(self, pid):
        try:
            with closing(self._connect()) as db:
                prior = db.execute("SELECT fault,digest FROM products WHERE pid=? AND pending=1",
                                   (pid,)).fetchone()
        except sqlite3.Error:
            # Never depend on potentially stale cutouts when state is unavailable.
            return dict(route="fresh", status="unavailable")
        if prior:
            return dict(route="fresh", status="pending", previous_check=prior[0],
                        previous_digest=prior[1])
        return dict(route="normal", status="clear")

    def finish(self, frame, evidence, *, extraction_failed, errors, verified):
        """Called by the serialized engine. Never grants permission to release."""
        fault = "extraction" if extraction_failed else next(
            (PRODUCT_CHECKS[e] for e in errors if e in PRODUCT_CHECKS), None)
        retry = evidence["status"] == "pending"
        if not fault and not (retry and verified):
            return
        digest = source_digest(frame)
        check = fault or evidence["previous_check"]
        evidence.update(check=check, digest=digest)
        if retry:
            previous = evidence["previous_digest"]
            evidence["catalogue_photos"] = ("unknown" if not previous or not digest else
                                             "unchanged" if previous == digest else "changed")
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                prior = db.execute("SELECT failures,rechecks,recovered FROM products WHERE pid=?",
                                   (frame.pid,)).fetchone()
                failures, rechecks, recovered = prior or (0, 0, 0)
                # REPLACE assigns a fresh rowid. Keep active regressions ahead
                # of closed history, then keep the most recent in each tier.
                db.execute("INSERT OR REPLACE INTO products VALUES (?,?,?,?,?,?,?)",
                           (frame.pid, check, digest, int(bool(fault)), failures + bool(fault),
                            rechecks + retry, recovered + (retry and not fault)))
                db.execute("""DELETE FROM products WHERE rowid IN (
                    SELECT rowid FROM products ORDER BY pending DESC,rowid DESC LIMIT -1 OFFSET ?
                )""", (self.limit,))
        except sqlite3.Error:
            evidence["status"] = "unavailable"
            return
        evidence["status"] = "flagged" if fault else "recovered"
