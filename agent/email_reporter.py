"""Email reporter for code scanner results using SendGrid."""

import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger("scanner.email")


@dataclass
class ScanSummary:
    """Summary of a scan run."""
    scan_type: str  # "nightly" or "weekly"
    start_time: datetime
    duration_seconds: float
    files_scanned: int
    total_findings: int
    new_findings: int
    duplicate_findings: int
    tickets_created: int
    findings_by_severity: dict
    findings_by_type: dict
    findings_by_repo: dict
    top_issues: list


class EmailReporter:
    """Sends scan report emails via SendGrid."""

    def __init__(
        self,
        db_path: str = "data/findings.db",
        from_email: str = None,
        to_email: str = None
    ):
        self.db_path = Path(db_path)
        self.from_email = from_email or os.getenv("EMAIL_FROM")
        self.to_email = to_email or os.getenv("EMAIL_TO")
        self._sendgrid = None

    def _get_sendgrid_client(self):
        """Lazy-load SendGrid client.

        Gets API key from SENDGRID_API_KEY environment variable.
        """
        if self._sendgrid is None:
            import sendgrid

            api_key = os.environ.get("SENDGRID_API_KEY")

            if not api_key:
                raise ValueError("SENDGRID_API_KEY not found in environment")

            self._sendgrid = sendgrid.SendGridAPIClient(api_key=api_key)
        return self._sendgrid

    def _query_findings_since(self, since: datetime) -> dict:
        """Query findings from the database since a given time."""
        if not self.db_path.exists():
            return {"total": 0, "by_severity": {}, "by_type": {}, "by_status": {}, "recent": []}

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            cursor = conn.execute("""
                SELECT COUNT(*) FROM findings
                WHERE first_seen >= ?
            """, (since.isoformat(),))
            total_new = cursor.fetchone()[0]

            cursor = conn.execute("""
                SELECT severity, COUNT(*) FROM findings
                WHERE first_seen >= ?
                GROUP BY severity
            """, (since.isoformat(),))
            by_severity = dict(cursor.fetchall())

            cursor = conn.execute("""
                SELECT finding_type, COUNT(*) FROM findings
                WHERE first_seen >= ?
                GROUP BY finding_type
            """, (since.isoformat(),))
            by_type = dict(cursor.fetchall())

            cursor = conn.execute("""
                SELECT status, COUNT(*) FROM findings
                WHERE first_seen >= ?
                GROUP BY status
            """, (since.isoformat(),))
            by_status = dict(cursor.fetchall())

            cursor = conn.execute("""
                SELECT file_path, line_start, finding_type, severity, title, jira_key
                FROM findings
                WHERE first_seen >= ?
                ORDER BY
                    CASE severity
                        WHEN 'critical' THEN 1
                        WHEN 'high' THEN 2
                        WHEN 'medium' THEN 3
                        WHEN 'low' THEN 4
                        ELSE 5
                    END,
                    first_seen DESC
                LIMIT 10
            """, (since.isoformat(),))
            recent = [dict(row) for row in cursor.fetchall()]

            return {
                "total": total_new,
                "by_severity": by_severity,
                "by_type": by_type,
                "by_status": by_status,
                "recent": recent
            }

    def _query_all_stats(self) -> dict:
        """Query overall statistics from the database."""
        if not self.db_path.exists():
            return {"total": 0, "with_tickets": 0, "by_status": {}}

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM findings")
            total = cursor.fetchone()[0]

            cursor = conn.execute("SELECT COUNT(*) FROM findings WHERE jira_key IS NOT NULL")
            with_tickets = cursor.fetchone()[0]

            cursor = conn.execute("SELECT status, COUNT(*) FROM findings GROUP BY status")
            by_status = dict(cursor.fetchall())

            cursor = conn.execute("SELECT COUNT(*) FROM scanned_files")
            files_scanned = cursor.fetchone()[0]

            return {
                "total": total,
                "with_tickets": with_tickets,
                "by_status": by_status,
                "files_scanned": files_scanned
            }

    def _format_daily_html(
        self,
        summary: ScanSummary,
        findings_data: dict,
        overall_stats: dict
    ) -> str:
        """Format daily summary as HTML email."""
        scan_date = summary.start_time.strftime("%Y-%m-%d")
        duration_min = summary.duration_seconds / 60
        jira_domain = os.getenv("JIRA_DOMAIN", "your-domain.atlassian.net")

        severity_colors = {
            "critical": "#dc3545",
            "high": "#fd7e14",
            "medium": "#ffc107",
            "low": "#28a745",
            "info": "#17a2b8"
        }

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #333; background: #f5f5f5; }}
        .container {{ max-width: 700px; margin: 0 auto; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #667eea; border-bottom: 3px solid #667eea; padding-bottom: 10px; margin-top: 0; }}
        h2 {{ color: #764ba2; margin-top: 30px; font-size: 1.2em; }}
        .stat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin: 20px 0; }}
        .stat-box {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 8px; text-align: center; color: white; }}
        .stat-number {{ font-size: 2em; font-weight: bold; }}
        .stat-label {{ font-size: 0.85em; opacity: 0.9; }}
        .severity-badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; color: white; font-size: 0.8em; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.9em; }}
        th {{ background: #667eea; color: white; padding: 10px; text-align: left; }}
        td {{ padding: 10px; border-bottom: 1px solid #eee; }}
        tr:hover {{ background: #f8f9fa; }}
        .finding-title {{ font-weight: 500; }}
        .finding-file {{ color: #666; font-size: 0.85em; font-family: monospace; }}
        .jira-link {{ color: #667eea; text-decoration: none; font-weight: bold; }}
        .no-findings {{ background: #d4edda; color: #155724; padding: 20px; border-radius: 8px; text-align: center; }}
        .footer {{ margin-top: 30px; padding-top: 20px; border-top: 2px solid #eee; color: #666; font-size: 0.85em; text-align: center; }}
        .scan-type {{ background: #e9ecef; padding: 5px 15px; border-radius: 20px; font-size: 0.8em; text-transform: uppercase; letter-spacing: 1px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Code Scanner Daily Report</h1>
        <p>
            <span class="scan-type">{summary.scan_type} scan</span>
            &nbsp;&nbsp;{scan_date} &bull; {duration_min:.1f} minutes
        </p>

        <div class="stat-grid">
            <div class="stat-box">
                <div class="stat-number">{summary.files_scanned}</div>
                <div class="stat-label">Files Scanned</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{findings_data['total']}</div>
                <div class="stat-label">New Findings</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{summary.tickets_created}</div>
                <div class="stat-label">JIRA Tickets</div>
            </div>
        </div>
"""

        if findings_data["by_severity"]:
            html += """
        <h2>Findings by Severity</h2>
        <table>
            <tr><th>Severity</th><th>Count</th></tr>
"""
            for sev in ["critical", "high", "medium", "low", "info"]:
                count = findings_data["by_severity"].get(sev, 0)
                if count > 0:
                    color = severity_colors.get(sev, "#666")
                    html += f'            <tr><td><span class="severity-badge" style="background:{color}">{sev.upper()}</span></td><td>{count}</td></tr>\n'
            html += "        </table>\n"

        if findings_data["recent"]:
            html += """
        <h2>Top Issues Found</h2>
        <table>
            <tr><th>Finding</th><th>Severity</th><th>Ticket</th></tr>
"""
            for f in findings_data["recent"][:8]:
                color = severity_colors.get(f["severity"], "#666")
                ticket = f'<a class="jira-link" href="https://{jira_domain}/browse/{f["jira_key"]}">{f["jira_key"]}</a>' if f["jira_key"] else "-"
                html += f"""            <tr>
                <td>
                    <div class="finding-title">{f['title'][:60]}{'...' if len(f['title']) > 60 else ''}</div>
                    <div class="finding-file">{f['file_path'].split('/')[-1]}:{f['line_start']}</div>
                </td>
                <td><span class="severity-badge" style="background:{color}">{f['severity'].upper()}</span></td>
                <td>{ticket}</td>
            </tr>
"""
            html += "        </table>\n"
        elif findings_data["total"] == 0:
            html += """
        <div class="no-findings">
            No new issues found today. Your code is looking good!
        </div>
"""

        html += f"""
        <h2>Overall Status</h2>
        <table>
            <tr><td>Total tracked findings</td><td><strong>{overall_stats['total']}</strong></td></tr>
            <tr><td>With JIRA tickets</td><td><strong>{overall_stats['with_tickets']}</strong></td></tr>
            <tr><td>Files in scan history</td><td><strong>{overall_stats.get('files_scanned', 0)}</strong></td></tr>
        </table>

        <div class="footer">
            <p>Generated by LLM Code Scanner</p>
            <p>View all tickets: <a href="https://{jira_domain}/issues/?jql=labels%3Dcode-scanner">JIRA Dashboard</a></p>
        </div>
    </div>
</body>
</html>
"""
        return html

    def _format_weekly_html(
        self,
        findings_7d: dict,
        findings_30d: dict,
        overall_stats: dict
    ) -> str:
        """Format weekly overview as HTML email."""
        today = datetime.now().strftime("%Y-%m-%d")
        jira_domain = os.getenv("JIRA_DOMAIN", "your-domain.atlassian.net")

        severity_colors = {
            "critical": "#dc3545",
            "high": "#fd7e14",
            "medium": "#ffc107",
            "low": "#28a745",
            "info": "#17a2b8"
        }

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #333; background: #f5f5f5; }}
        .container {{ max-width: 700px; margin: 0 auto; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #764ba2; border-bottom: 3px solid #764ba2; padding-bottom: 10px; margin-top: 0; }}
        h2 {{ color: #667eea; margin-top: 30px; font-size: 1.2em; }}
        .stat-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
        .stat-box {{ background: linear-gradient(135deg, #764ba2 0%, #667eea 100%); padding: 15px; border-radius: 8px; text-align: center; color: white; }}
        .stat-number {{ font-size: 1.8em; font-weight: bold; }}
        .stat-label {{ font-size: 0.75em; opacity: 0.9; }}
        .severity-badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; color: white; font-size: 0.8em; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.9em; }}
        th {{ background: #764ba2; color: white; padding: 10px; text-align: left; }}
        td {{ padding: 10px; border-bottom: 1px solid #eee; }}
        tr:hover {{ background: #f8f9fa; }}
        .status-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 0.75em; }}
        .status-new {{ background: #ffc107; color: #000; }}
        .status-ticketed {{ background: #17a2b8; color: white; }}
        .status-resolved {{ background: #28a745; color: white; }}
        .footer {{ margin-top: 30px; padding-top: 20px; border-top: 2px solid #eee; color: #666; font-size: 0.85em; text-align: center; }}
        .comparison {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0; }}
        .comparison-box {{ background: #f8f9fa; padding: 15px; border-radius: 8px; }}
        .comparison-title {{ font-weight: bold; color: #667eea; margin-bottom: 10px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Weekly Code Quality Overview</h1>
        <p>Week ending {today}</p>

        <div class="stat-grid">
            <div class="stat-box">
                <div class="stat-number">{findings_7d['total']}</div>
                <div class="stat-label">This Week</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{findings_30d['total']}</div>
                <div class="stat-label">Last 30 Days</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{overall_stats['with_tickets']}</div>
                <div class="stat-label">Total Tickets</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{overall_stats.get('files_scanned', 0)}</div>
                <div class="stat-label">Files Covered</div>
            </div>
        </div>

        <h2>This Week's Findings by Severity</h2>
        <div class="comparison">
            <div class="comparison-box">
                <div class="comparison-title">This Week</div>
"""

        for sev in ["critical", "high", "medium", "low", "info"]:
            count_7d = findings_7d["by_severity"].get(sev, 0)
            if count_7d > 0:
                color = severity_colors.get(sev, "#666")
                html += f'                <span class="severity-badge" style="background:{color}">{sev.upper()}: {count_7d}</span> '

        html += """
            </div>
            <div class="comparison-box">
                <div class="comparison-title">Last 30 Days</div>
"""

        for sev in ["critical", "high", "medium", "low", "info"]:
            count_30d = findings_30d["by_severity"].get(sev, 0)
            if count_30d > 0:
                color = severity_colors.get(sev, "#666")
                html += f'                <span class="severity-badge" style="background:{color}">{sev.upper()}: {count_30d}</span> '

        html += """
            </div>
        </div>

        <h2>Finding Types Distribution</h2>
        <table>
            <tr><th>Type</th><th>This Week</th><th>30 Days</th></tr>
"""

        all_types = set(findings_7d["by_type"].keys()) | set(findings_30d["by_type"].keys())
        for ftype in sorted(all_types):
            count_7d = findings_7d["by_type"].get(ftype, 0)
            count_30d = findings_30d["by_type"].get(ftype, 0)
            html += f"            <tr><td>{ftype.replace('_', ' ').title()}</td><td>{count_7d}</td><td>{count_30d}</td></tr>\n"

        html += """        </table>

        <h2>Status Breakdown</h2>
        <table>
            <tr><th>Status</th><th>Count</th></tr>
"""

        status_styles = {
            "new": "status-new",
            "ticketed": "status-ticketed",
            "resolved": "status-resolved"
        }

        for status, count in overall_stats.get("by_status", {}).items():
            style = status_styles.get(status, "")
            html += f'            <tr><td><span class="status-pill {style}">{status.upper()}</span></td><td>{count}</td></tr>\n'

        html += f"""        </table>

        <h2>Critical & High Priority Issues (This Week)</h2>
"""

        critical_high = [f for f in findings_7d["recent"] if f["severity"] in ("critical", "high")]
        if critical_high:
            html += """        <table>
            <tr><th>Issue</th><th>Ticket</th></tr>
"""
            for f in critical_high[:10]:
                color = severity_colors.get(f["severity"], "#666")
                ticket = f'<a href="https://{jira_domain}/browse/{f["jira_key"]}" style="color:#667eea">{f["jira_key"]}</a>' if f["jira_key"] else "-"
                html += f"""            <tr>
                <td>
                    <span class="severity-badge" style="background:{color}">{f['severity'].upper()}</span>
                    {f['title'][:50]}{'...' if len(f['title']) > 50 else ''}
                    <br><small style="color:#666">{f['file_path'].split('/')[-1]}:{f['line_start']}</small>
                </td>
                <td>{ticket}</td>
            </tr>
"""
            html += "        </table>\n"
        else:
            html += '        <p style="color:#28a745">No critical or high priority issues this week!</p>\n'

        html += f"""
        <div class="footer">
            <p>Generated by LLM Code Scanner - Weekly Overview</p>
            <p>
                <a href="https://{jira_domain}/issues/?jql=labels%3Dcode-scanner">View All Tickets</a>
                &bull;
                <a href="https://{jira_domain}/issues/?jql=labels%3Dcode-scanner%20AND%20status%20!%3D%20Done">Open Issues</a>
            </p>
        </div>
    </div>
</body>
</html>
"""
        return html

    def send_email(self, subject: str, html_content: str) -> int:
        """Send an email via SendGrid."""
        from sendgrid.helpers.mail import Mail, Email, To, Content

        if not self.from_email or not self.to_email:
            logger.warning("Email addresses not configured (need from_email and to_email)")
            return None

        sg = self._get_sendgrid_client()

        message = Mail(
            from_email=Email(self.from_email),
            to_emails=To(self.to_email),
            subject=subject,
            html_content=Content("text/html", html_content)
        )

        response = sg.send(message)
        logger.info(f"Email sent: {subject} (status: {response.status_code})")
        return response.status_code

    def send_daily_report(
        self,
        scan_type: str = "nightly",
        files_scanned: int = 0,
        duration_seconds: float = 0,
        tickets_created: int = 0
    ) -> Optional[int]:
        """Send daily summary report after a scan run."""
        try:
            today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            findings_data = self._query_findings_since(today_start)
            overall_stats = self._query_all_stats()

            summary = ScanSummary(
                scan_type=scan_type,
                start_time=datetime.now(),
                duration_seconds=duration_seconds,
                files_scanned=files_scanned,
                total_findings=findings_data["total"],
                new_findings=findings_data["total"],
                duplicate_findings=0,
                tickets_created=tickets_created,
                findings_by_severity=findings_data["by_severity"],
                findings_by_type=findings_data["by_type"],
                findings_by_repo={},
                top_issues=findings_data["recent"]
            )

            html = self._format_daily_html(summary, findings_data, overall_stats)
            subject = f"Code Scanner: {findings_data['total']} findings ({scan_type} scan)"

            return self.send_email(subject, html)

        except Exception as e:
            logger.error(f"Failed to send daily report: {e}")
            return None

    def send_weekly_overview(self) -> Optional[int]:
        """Send weekly overview report."""
        try:
            now = datetime.now()
            findings_7d = self._query_findings_since(now - timedelta(days=7))
            findings_30d = self._query_findings_since(now - timedelta(days=30))
            overall_stats = self._query_all_stats()

            html = self._format_weekly_html(findings_7d, findings_30d, overall_stats)
            subject = f"Weekly Code Quality: {findings_7d['total']} new findings this week"

            return self.send_email(subject, html)

        except Exception as e:
            logger.error(f"Failed to send weekly overview: {e}")
            return None


def send_daily_report(
    db_path: str = "data/findings.db",
    scan_type: str = "nightly",
    files_scanned: int = 0,
    duration_seconds: float = 0,
    tickets_created: int = 0
) -> Optional[int]:
    """Convenience function to send daily report."""
    reporter = EmailReporter(db_path=db_path)
    return reporter.send_daily_report(
        scan_type=scan_type,
        files_scanned=files_scanned,
        duration_seconds=duration_seconds,
        tickets_created=tickets_created
    )


def send_weekly_overview(
    db_path: str = "data/findings.db"
) -> Optional[int]:
    """Convenience function to send weekly overview."""
    reporter = EmailReporter(db_path=db_path)
    return reporter.send_weekly_overview()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "weekly":
        print("Sending weekly overview...")
        status = send_weekly_overview()
    else:
        print("Sending daily report...")
        status = send_daily_report(
            scan_type="test",
            files_scanned=10,
            duration_seconds=120,
            tickets_created=2
        )

    print(f"Status: {status}")
