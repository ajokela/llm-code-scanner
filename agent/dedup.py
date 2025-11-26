"""Deduplication system for code scanner findings.

Prevents duplicate JIRA tickets by tracking findings across scan runs
using fingerprints stored in SQLite.
"""

import hashlib
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from .schemas import CodeFinding

logger = logging.getLogger("scanner.dedup")


class FindingStatus(str, Enum):
    """Status of a tracked finding."""
    NEW = "new"                    # Just discovered, not yet ticketed
    TICKETED = "ticketed"          # JIRA ticket created
    RESOLVED = "resolved"          # Code was fixed (finding no longer detected)
    IGNORED = "ignored"            # Manually marked as false positive
    WONT_FIX = "wont_fix"          # Acknowledged but won't be fixed


@dataclass
class TrackedFinding:
    """A finding tracked in the database."""
    fingerprint: str
    file_path: str
    line_start: int
    line_end: Optional[int]
    finding_type: str
    severity: str
    title: str
    status: FindingStatus
    jira_key: Optional[str]
    first_seen: datetime
    last_seen: datetime
    times_seen: int
    code_hash: Optional[str]


class FindingDeduplicator:
    """Tracks findings across scan runs to prevent duplicate tickets."""

    def __init__(self, db_path: str = "data/findings.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize the SQLite database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS findings (
                    fingerprint TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER,
                    finding_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT NOT NULL DEFAULT 'new',
                    jira_key TEXT,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    times_seen INTEGER NOT NULL DEFAULT 1,
                    code_hash TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_findings_file_path
                ON findings(file_path)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_findings_status
                ON findings(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_findings_jira_key
                ON findings(jira_key)
            """)
            # Table for tracking which files have been scanned
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scanned_files (
                    file_path TEXT PRIMARY KEY,
                    repository TEXT NOT NULL,
                    last_scanned TEXT NOT NULL,
                    scan_type TEXT NOT NULL DEFAULT 'weekly',
                    findings_count INTEGER NOT NULL DEFAULT 0,
                    scan_duration_seconds REAL,
                    file_hash TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_scanned_files_last_scanned
                ON scanned_files(last_scanned)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_scanned_files_repository
                ON scanned_files(repository)
            """)
            conn.commit()

    @staticmethod
    def generate_fingerprint(finding: CodeFinding) -> str:
        """Generate a unique fingerprint for a finding.

        The fingerprint is based on:
        - File path
        - Line range (with some tolerance for drift)
        - Finding type
        - Title (normalized)

        This allows the same issue to be recognized even if line numbers
        shift slightly due to code changes.
        """
        # Normalize title (lowercase, strip whitespace)
        normalized_title = finding.title.lower().strip()

        # Round line numbers to nearest 5 to allow for small drifts
        line_bucket = (finding.line_start // 5) * 5

        # Create fingerprint string
        fingerprint_source = "|".join([
            finding.file_path,
            str(line_bucket),
            finding.finding_type.value,
            normalized_title[:50]  # First 50 chars of title
        ])

        return hashlib.sha256(fingerprint_source.encode()).hexdigest()[:16]

    @staticmethod
    def generate_code_hash(code_snippet: Optional[str]) -> Optional[str]:
        """Generate a hash of the code snippet for change detection."""
        if not code_snippet:
            return None
        # Normalize whitespace before hashing
        normalized = " ".join(code_snippet.split())
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def is_duplicate(self, finding: CodeFinding) -> tuple[bool, Optional[TrackedFinding]]:
        """Check if a finding is a duplicate of an existing tracked finding.

        Returns:
            (is_duplicate, existing_finding) - True if duplicate, with the existing record
        """
        fingerprint = self.generate_fingerprint(finding)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM findings WHERE fingerprint = ?",
                (fingerprint,)
            )
            row = cursor.fetchone()

            if row:
                tracked = TrackedFinding(
                    fingerprint=row["fingerprint"],
                    file_path=row["file_path"],
                    line_start=row["line_start"],
                    line_end=row["line_end"],
                    finding_type=row["finding_type"],
                    severity=row["severity"],
                    title=row["title"],
                    status=FindingStatus(row["status"]),
                    jira_key=row["jira_key"],
                    first_seen=datetime.fromisoformat(row["first_seen"]),
                    last_seen=datetime.fromisoformat(row["last_seen"]),
                    times_seen=row["times_seen"],
                    code_hash=row["code_hash"]
                )
                return True, tracked

            return False, None

    def should_create_ticket(self, finding: CodeFinding) -> tuple[bool, str]:
        """Determine if a JIRA ticket should be created for this finding.

        Returns:
            (should_create, reason) - Whether to create and why/why not
        """
        is_dup, existing = self.is_duplicate(finding)

        if not is_dup:
            return True, "New finding - no existing record"

        # Check status of existing finding
        if existing.status == FindingStatus.TICKETED:
            return False, f"Already ticketed as {existing.jira_key}"

        if existing.status == FindingStatus.IGNORED:
            return False, "Marked as ignored/false positive"

        if existing.status == FindingStatus.WONT_FIX:
            return False, "Marked as won't fix"

        if existing.status == FindingStatus.RESOLVED:
            # Code was fixed but issue reappeared - might be a regression
            return True, f"Regression detected - was resolved, now reappeared (seen {existing.times_seen} times before)"

        if existing.status == FindingStatus.NEW:
            # Was found before but never ticketed - create ticket now
            return True, f"Previously seen {existing.times_seen} times but never ticketed"

        return False, f"Unknown status: {existing.status}"

    def track_finding(
        self,
        finding: CodeFinding,
        status: FindingStatus = FindingStatus.NEW,
        jira_key: Optional[str] = None
    ) -> str:
        """Track a finding in the database.

        Returns:
            The fingerprint of the finding
        """
        fingerprint = self.generate_fingerprint(finding)
        code_hash = self.generate_code_hash(finding.code_snippet)
        now = datetime.now().isoformat()

        with sqlite3.connect(self.db_path) as conn:
            # Check if exists
            cursor = conn.execute(
                "SELECT fingerprint, times_seen FROM findings WHERE fingerprint = ?",
                (fingerprint,)
            )
            existing = cursor.fetchone()

            if existing:
                # Update existing record
                conn.execute("""
                    UPDATE findings SET
                        last_seen = ?,
                        times_seen = times_seen + 1,
                        status = CASE
                            WHEN ? IS NOT NULL THEN ?
                            ELSE status
                        END,
                        jira_key = COALESCE(?, jira_key),
                        code_hash = ?,
                        updated_at = ?
                    WHERE fingerprint = ?
                """, (now, status.value if status else None, status.value if status else None,
                      jira_key, code_hash, now, fingerprint))
                logger.debug(f"Updated existing finding {fingerprint} (seen {existing[1] + 1} times)")
            else:
                # Insert new record
                conn.execute("""
                    INSERT INTO findings (
                        fingerprint, file_path, line_start, line_end,
                        finding_type, severity, title, description,
                        status, jira_key, first_seen, last_seen,
                        times_seen, code_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """, (
                    fingerprint, finding.file_path, finding.line_start,
                    finding.line_end, finding.finding_type.value,
                    finding.severity.value, finding.title, finding.description,
                    status.value, jira_key, now, now, code_hash
                ))
                logger.debug(f"Tracked new finding {fingerprint}")

            conn.commit()

        return fingerprint

    def mark_ticketed(self, finding: CodeFinding, jira_key: str) -> str:
        """Mark a finding as having a JIRA ticket created."""
        return self.track_finding(finding, FindingStatus.TICKETED, jira_key)

    def mark_resolved(self, fingerprint: str):
        """Mark a finding as resolved (code was fixed)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE findings SET status = ?, updated_at = ? WHERE fingerprint = ?",
                (FindingStatus.RESOLVED.value, datetime.now().isoformat(), fingerprint)
            )
            conn.commit()

    def mark_ignored(self, fingerprint: str):
        """Mark a finding as ignored (false positive)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE findings SET status = ?, updated_at = ? WHERE fingerprint = ?",
                (FindingStatus.IGNORED.value, datetime.now().isoformat(), fingerprint)
            )
            conn.commit()

    def get_stats(self) -> dict:
        """Get statistics about tracked findings."""
        with sqlite3.connect(self.db_path) as conn:
            stats = {}

            # Count by status
            cursor = conn.execute(
                "SELECT status, COUNT(*) FROM findings GROUP BY status"
            )
            stats["by_status"] = dict(cursor.fetchall())

            # Total count
            cursor = conn.execute("SELECT COUNT(*) FROM findings")
            stats["total"] = cursor.fetchone()[0]

            # Recent findings (last 7 days)
            cursor = conn.execute("""
                SELECT COUNT(*) FROM findings
                WHERE first_seen >= datetime('now', '-7 days')
            """)
            stats["new_last_7_days"] = cursor.fetchone()[0]

            # Findings with tickets
            cursor = conn.execute(
                "SELECT COUNT(*) FROM findings WHERE jira_key IS NOT NULL"
            )
            stats["with_tickets"] = cursor.fetchone()[0]

            return stats

    def cleanup_resolved(self, days_old: int = 30):
        """Remove resolved findings older than N days."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                DELETE FROM findings
                WHERE status = 'resolved'
                AND updated_at < datetime('now', ? || ' days')
            """, (f"-{days_old}",))
            deleted = cursor.rowcount
            conn.commit()

            if deleted > 0:
                logger.info(f"Cleaned up {deleted} old resolved findings")

            return deleted

    def filter_duplicates(self, findings: list[CodeFinding]) -> tuple[list[CodeFinding], list[CodeFinding]]:
        """Filter a list of findings into new and duplicate.

        Returns:
            (new_findings, duplicate_findings)
        """
        new_findings = []
        duplicates = []

        for finding in findings:
            should_create, reason = self.should_create_ticket(finding)
            if should_create:
                new_findings.append(finding)
                logger.debug(f"New finding: {finding.title} - {reason}")
            else:
                duplicates.append(finding)
                logger.debug(f"Duplicate skipped: {finding.title} - {reason}")

        return new_findings, duplicates

    # ==================== File Scan Tracking ====================

    def record_file_scan(
        self,
        file_path: str,
        repository: str,
        findings_count: int = 0,
        scan_duration_seconds: float = None,
        file_hash: str = None,
        scan_type: str = "weekly"
    ):
        """Record that a file has been scanned."""
        now = datetime.now().isoformat()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO scanned_files (
                    file_path, repository, last_scanned, scan_type,
                    findings_count, scan_duration_seconds, file_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    last_scanned = excluded.last_scanned,
                    scan_type = excluded.scan_type,
                    findings_count = excluded.findings_count,
                    scan_duration_seconds = excluded.scan_duration_seconds,
                    file_hash = COALESCE(excluded.file_hash, file_hash),
                    updated_at = ?
            """, (file_path, repository, now, scan_type,
                  findings_count, scan_duration_seconds, file_hash, now))
            conn.commit()

        logger.debug(f"Recorded scan: {file_path} ({findings_count} findings)")

    def get_last_scan_time(self, file_path: str) -> Optional[datetime]:
        """Get the last time a file was scanned."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT last_scanned FROM scanned_files WHERE file_path = ?",
                (file_path,)
            )
            row = cursor.fetchone()
            if row:
                return datetime.fromisoformat(row[0])
            return None

    def needs_rescan(self, file_path: str, rescan_after_days: int = 30) -> bool:
        """Check if a file needs to be rescanned.

        Args:
            file_path: Path to the file
            rescan_after_days: Rescan files older than this many days (0 = never rescan)

        Returns:
            True if file should be scanned (never scanned or old enough)
        """
        last_scan = self.get_last_scan_time(file_path)

        if last_scan is None:
            return True  # Never scanned

        if rescan_after_days == 0:
            return False  # Never rescan

        days_since_scan = (datetime.now() - last_scan).days
        return days_since_scan >= rescan_after_days

    def filter_files_needing_scan(
        self,
        files: list[str],
        rescan_after_days: int = 30
    ) -> tuple[list[str], list[str]]:
        """Filter a list of files into those needing scan and those to skip.

        Returns:
            (files_to_scan, files_to_skip)
        """
        to_scan = []
        to_skip = []

        for file_path in files:
            if self.needs_rescan(file_path, rescan_after_days):
                to_scan.append(file_path)
            else:
                to_skip.append(file_path)

        return to_scan, to_skip

    def get_unscanned_files(self, files: list[str]) -> list[str]:
        """Get files that have never been scanned."""
        with sqlite3.connect(self.db_path) as conn:
            # Get all scanned file paths
            cursor = conn.execute("SELECT file_path FROM scanned_files")
            scanned = {row[0] for row in cursor.fetchall()}

        return [f for f in files if f not in scanned]

    def prioritize_files_for_scan(
        self,
        files: list[str],
        rescan_after_days: int = 30
    ) -> list[str]:
        """Sort files by priority: unscanned first, then oldest scans.

        Args:
            files: List of file paths to prioritize
            rescan_after_days: Age threshold for rescanning

        Returns:
            Sorted list with unscanned files first, then oldest scans
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT file_path, last_scanned FROM scanned_files"
            )
            scan_times = {row["file_path"]: datetime.fromisoformat(row["last_scanned"])
                         for row in cursor.fetchall()}

        # Separate unscanned from scanned
        unscanned = []
        scanned_with_times = []

        for file_path in files:
            if file_path not in scan_times:
                unscanned.append(file_path)
            else:
                scanned_with_times.append((file_path, scan_times[file_path]))

        # Sort scanned files by age (oldest first)
        scanned_with_times.sort(key=lambda x: x[1])

        # Filter to only include files old enough for rescan
        if rescan_after_days > 0:
            cutoff = datetime.now()
            eligible_scanned = [
                f for f, t in scanned_with_times
                if (cutoff - t).days >= rescan_after_days
            ]
        else:
            eligible_scanned = []

        # Unscanned first, then oldest eligible scanned files
        return unscanned + eligible_scanned

    def get_scan_stats(self) -> dict:
        """Get statistics about scanned files."""
        with sqlite3.connect(self.db_path) as conn:
            stats = {}

            # Total scanned files
            cursor = conn.execute("SELECT COUNT(*) FROM scanned_files")
            stats["total_scanned"] = cursor.fetchone()[0]

            # By repository
            cursor = conn.execute(
                "SELECT repository, COUNT(*) FROM scanned_files GROUP BY repository"
            )
            stats["by_repository"] = dict(cursor.fetchall())

            # Recent scans (last 7 days)
            cursor = conn.execute("""
                SELECT COUNT(*) FROM scanned_files
                WHERE last_scanned >= datetime('now', '-7 days')
            """)
            stats["scanned_last_7_days"] = cursor.fetchone()[0]

            # Average scan duration
            cursor = conn.execute(
                "SELECT AVG(scan_duration_seconds) FROM scanned_files WHERE scan_duration_seconds IS NOT NULL"
            )
            avg_duration = cursor.fetchone()[0]
            stats["avg_scan_duration"] = round(avg_duration, 1) if avg_duration else None

            # Total findings from scans
            cursor = conn.execute(
                "SELECT SUM(findings_count) FROM scanned_files"
            )
            stats["total_findings"] = cursor.fetchone()[0] or 0

            return stats
