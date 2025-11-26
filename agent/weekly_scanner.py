"""Weekly deep code scanner using Ollama for complex reasoning."""

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.logging import RichHandler
from tenacity import retry, stop_after_attempt, wait_exponential

from .schemas import CodeFinding, FindingType, ScanResult, Severity
from .tools import ScannerTools
from .dedup import FindingDeduplicator, FindingStatus
from .email_reporter import EmailReporter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("weekly_scanner")
console = Console()


class WeeklyDeepScanner:
    """Weekly scanner using Ollama for deep analysis of complex code patterns."""

    def __init__(self, config_path: str = None):
        # Default to local path, fallback to Docker path
        if config_path is None:
            local_config = Path(__file__).parent.parent / "config" / "weekly_deep_config.yaml"
            if local_config.exists():
                config_path = str(local_config)
            else:
                config_path = "/app/config/weekly_deep_config.yaml"
        self.config = self._load_config(config_path)

        # Projects root from config or environment
        projects_root = os.getenv("PROJECTS_ROOT", self.config.get("projects_root", "/projects"))
        self.tools = ScannerTools(projects_root=projects_root)

        # Ollama connection
        ollama_host = os.getenv("OLLAMA_HOST", self.config["ollama"]["host"])
        ollama_port = os.getenv("OLLAMA_PORT", self.config["ollama"]["port"])
        self.ollama_url = f"http://{ollama_host}:{ollama_port}"
        self.model = self.config["ollama"]["model"]
        self.timeout = self.config["ollama"].get("timeout_seconds", 300)

        # Load deep analysis prompts
        self.system_prompt = self._load_prompt("weekly/system.txt")
        self.analysis_prompt = self._load_prompt("weekly/analysis.txt")

        # State
        self.findings: list[CodeFinding] = []
        self.files_scanned: set[str] = set()
        self.max_files = int(os.getenv("MAX_FILES", self.config["schedule"]["max_files"]))

        # Deduplication (shared with nightly scanner)
        dedup_db = self.config.get("dedup", {}).get("db_path", "data/findings.db")
        self.deduplicator = FindingDeduplicator(db_path=dedup_db)
        self.dedup_enabled = self.config.get("dedup", {}).get("enabled", True)

        # File scan tracking - rescan after N days (0 = never rescan previously scanned files)
        self.rescan_after_days = self.config["schedule"].get("rescan_after_days", 30)

        # Email reporter
        email_config = self.config.get("email", {})
        self.email_enabled = email_config.get("enabled", False)
        if self.email_enabled:
            self.email_reporter = EmailReporter(
                db_path=dedup_db,
                from_email=email_config.get("from_email"),
                to_email=email_config.get("to_email")
            )
        self.send_daily_report = email_config.get("send_daily_report", True)
        self.send_weekly_overview = email_config.get("send_weekly_overview", True)

    def _load_config(self, path: str) -> dict:
        """Load YAML configuration."""
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def _load_prompt(self, name: str) -> str:
        """Load a prompt template."""
        prompt_path = Path("/app/prompts") / name
        if prompt_path.exists():
            return prompt_path.read_text()
        # Fallback to local path
        local_path = Path(__file__).parent.parent / "prompts" / name
        if local_path.exists():
            return local_path.read_text()
        return ""

    def check_ollama_health(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if self.model in model_names or f"{self.model}:latest" in model_names:
                    return True
                logger.warning(f"Model {self.model} not found. Available: {model_names}")
                return False
            return False
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=5, max=30))
    def _call_ollama(self, messages: list[dict]) -> str:
        """Call Ollama API with chat messages."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
            }
        }

        logger.debug(f"Calling Ollama with {len(messages)} messages")
        start_time = time.time()

        response = requests.post(
            f"{self.ollama_url}/api/chat",
            json=payload,
            timeout=self.timeout
        )

        elapsed = time.time() - start_time
        logger.debug(f"Ollama response in {elapsed:.1f}s")

        if response.status_code != 200:
            raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

        result = response.json()
        return result.get("message", {}).get("content", "")

    def _parse_findings_from_response(self, response: str, file_path: str) -> list[CodeFinding]:
        """Parse findings from LLM response (may be free-form or JSON)."""
        findings = []

        # Try to find JSON arrays in the response
        json_pattern = r'\[[\s\S]*?\{[\s\S]*?"file_path"[\s\S]*?\}[\s\S]*?\]'
        json_matches = re.findall(json_pattern, response)

        for json_str in json_matches:
            try:
                data = json.loads(json_str)
                if isinstance(data, list):
                    for item in data:
                        try:
                            if "file_path" not in item or not item["file_path"]:
                                item["file_path"] = file_path
                            finding = CodeFinding(**item)
                            findings.append(finding)
                        except ValidationError as e:
                            logger.debug(f"Invalid finding item: {e}")
            except json.JSONDecodeError:
                continue

        # Also try to find individual JSON objects
        obj_pattern = r'\{[\s\S]*?"file_path"[\s\S]*?"finding_type"[\s\S]*?\}'
        obj_matches = re.findall(obj_pattern, response)

        for json_str in obj_matches:
            try:
                item = json.loads(json_str)
                if "file_path" not in item or not item["file_path"]:
                    item["file_path"] = file_path
                finding = CodeFinding(**item)
                if not any(f.title == finding.title and f.line_start == finding.line_start for f in findings):
                    findings.append(finding)
            except (json.JSONDecodeError, ValidationError):
                continue

        return findings

    def _analyze_code_deep(self, file_path: str, content: str) -> list[CodeFinding]:
        """Perform deep analysis of code using chain-of-thought reasoning."""
        ext = Path(file_path).suffix.lower()
        lang_map = {
            ".rs": "Rust",
            ".py": "Python",
            ".kt": "Kotlin",
            ".swift": "Swift",
            ".ts": "TypeScript",
            ".tsx": "TypeScript/React",
            ".js": "JavaScript",
            ".jsx": "JavaScript/React",
            ".go": "Go",
            ".java": "Java",
            ".rb": "Ruby",
            ".c": "C",
            ".cpp": "C++",
            ".cs": "C#",
        }
        language = lang_map.get(ext, "Unknown")

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"""{self.analysis_prompt}

Language: {language}
File: {file_path}

```{ext.lstrip('.')}
{content}
```

Remember: Think step-by-step, trace execution paths, consider edge cases, and only report findings with >80% confidence.

Return findings as a JSON array."""}
        ]

        try:
            response = self._call_ollama(messages)
            findings = self._parse_findings_from_response(response, file_path)

            if "STEP 1:" in response or "Step 1:" in response:
                logger.debug("LLM provided step-by-step reasoning")

            return findings

        except Exception as e:
            logger.error(f"Deep analysis failed for {file_path}: {e}")
            return []

    def scan_file(self, file_path: str) -> list[CodeFinding]:
        """Scan a single file with deep analysis."""
        if file_path in self.files_scanned:
            return []

        logger.info(f"Deep scanning: {file_path}")
        self.files_scanned.add(file_path)

        result = self.tools.read_file(file_path, max_lines=800)
        if "error" in result:
            logger.warning(f"Could not read {file_path}: {result['error']}")
            return []

        findings = self._analyze_code_deep(file_path, result["content"])

        threshold = self.config["jira"]["confidence_threshold"]
        findings = [f for f in findings if f.confidence >= threshold]

        if findings:
            logger.info(f"  Found {len(findings)} potential issues")
            for f in findings:
                logger.info(f"    - [{f.severity.value}] {f.title}")

        self.findings.extend(findings)
        return findings

    def scan_repository(self, repo_config: dict) -> ScanResult:
        """Scan a repository with deep analysis focus."""
        start_time = time.time()
        repo_name = repo_config["name"]
        repo_path = repo_config["path"]

        logger.info(f"[bold cyan]Starting deep scan of {repo_name}[/bold cyan]")

        all_files = []
        for pattern in repo_config.get("scan_patterns", ["**/*"]):
            result = self.tools.list_files(repo_path, pattern=pattern)
            if "files" in result:
                all_files.extend(result["files"])

        all_files = list(set(all_files))
        exclude_patterns = repo_config.get("exclude_patterns", [])
        for exclude in exclude_patterns:
            all_files = [f for f in all_files if exclude.replace("**", "") not in f]

        files_to_scan = self.deduplicator.prioritize_files_for_scan(
            all_files, self.rescan_after_days
        )

        unscanned = self.deduplicator.get_unscanned_files(all_files)
        num_unscanned = len([f for f in files_to_scan if f in unscanned])
        num_rescan = len(files_to_scan) - num_unscanned

        logger.info(f"Found {len(all_files)} total files ({num_unscanned} unscanned, {num_rescan} due for rescan)")

        repo_findings = []
        files_to_process = files_to_scan[:self.max_files - len(self.files_scanned)]

        for file_path in files_to_process:
            if len(self.files_scanned) >= self.max_files:
                logger.warning(f"Max files ({self.max_files}) reached, stopping scan")
                break

            file_start_time = time.time()
            findings = self.scan_file(file_path)
            file_duration = time.time() - file_start_time

            self.deduplicator.record_file_scan(
                file_path=file_path,
                repository=repo_name,
                findings_count=len(findings),
                scan_duration_seconds=file_duration,
                scan_type="weekly"
            )

            repo_findings.extend(findings)

            cooldown = self.config["schedule"]["cooldown_seconds"]
            time.sleep(cooldown)

        duration = time.time() - start_time

        return ScanResult(
            repository=repo_name,
            files_scanned=len(self.files_scanned),
            findings=repo_findings,
            duration_seconds=duration,
            iterations_used=len(self.files_scanned)
        )

    def create_jira_tickets(self, findings: list[CodeFinding]):
        """Create JIRA tickets for findings."""
        if not self.config["jira"]["enabled"]:
            return

        jira_domain = os.getenv("JIRA_DOMAIN")
        jira_email = os.getenv("JIRA_EMAIL")
        jira_api_key = os.getenv("JIRA_API_KEY")

        if not all([jira_domain, jira_email, jira_api_key]):
            logger.warning("JIRA credentials not configured")
            return

        jira_base_url = f"https://{jira_domain}/rest/api/3"

        max_tickets = self.config["jira"].get("max_tickets_per_run", 5)
        review_threshold = self.config["jira"].get("review_threshold", 3)
        ticket_delay = self.config["jira"].get("ticket_delay_seconds", 3)

        if self.dedup_enabled:
            new_findings, duplicates = self.deduplicator.filter_duplicates(findings)
            if duplicates:
                logger.info(f"Skipped {len(duplicates)} duplicate findings")
            for finding in findings:
                self.deduplicator.track_finding(finding)
            findings = new_findings

        if not findings:
            logger.info("No new findings to create tickets for")
            return

        if len(findings) > review_threshold:
            logger.warning(f"Found {len(findings)} issues - creating summary ticket")
            self._create_summary_ticket(findings, jira_base_url, jira_email, jira_api_key, jira_domain)
            return

        tickets_created = 0
        for finding in findings:
            if tickets_created >= max_tickets:
                logger.warning(f"Reached max ticket limit ({max_tickets})")
                break

            priority_map = {
                Severity.CRITICAL: "Highest",
                Severity.HIGH: "High",
                Severity.MEDIUM: "Medium",
                Severity.LOW: "Low",
                Severity.INFO: "Lowest"
            }

            issue_type = "Bug" if finding.finding_type == FindingType.BUG else "Task"

            desc_text = f"[Deep Scan] Auto-detected by Weekly Code Scanner\n\n"
            desc_text += f"File: {finding.file_path}\n"
            desc_text += f"Lines: {finding.line_start}-{finding.line_end or finding.line_start}\n"
            desc_text += f"Type: {finding.finding_type.value}\n"
            desc_text += f"Confidence: {finding.confidence:.0%}\n\n"
            desc_text += f"Description:\n{finding.description}\n"
            if finding.suggestion:
                desc_text += f"\nSuggested Fix:\n{finding.suggestion}\n"
            if finding.code_snippet:
                desc_text += f"\nCode Snippet:\n```\n{finding.code_snippet}\n```"

            payload = {
                "fields": {
                    "project": {"key": self.config["jira"]["project_key"]},
                    "summary": f"[Deep] {finding.title}",
                    "description": {
                        "type": "doc",
                        "version": 1,
                        "content": [{"type": "paragraph", "content": [{"type": "text", "text": desc_text}]}]
                    },
                    "issuetype": {"name": issue_type},
                    "priority": {"name": priority_map.get(finding.severity, "Medium")},
                    "labels": self.config["jira"]["labels"]
                }
            }

            try:
                response = requests.post(
                    f"{jira_base_url}/issue",
                    json=payload,
                    auth=(jira_email, jira_api_key),
                    headers={"Content-Type": "application/json", "Accept": "application/json"}
                )

                if response.status_code == 201:
                    issue_key = response.json().get("key")
                    logger.info(f"Created JIRA ticket: {issue_key}")
                    logger.info(f"  URL: https://{jira_domain}/browse/{issue_key}")
                    if self.dedup_enabled:
                        self.deduplicator.mark_ticketed(finding, issue_key)
                    tickets_created += 1
                    time.sleep(ticket_delay)
                else:
                    logger.warning(f"Failed to create ticket: {response.status_code}")

            except Exception as e:
                logger.error(f"JIRA API error: {e}")

        logger.info(f"Created {tickets_created} JIRA tickets from deep scan")

    def _create_summary_ticket(self, findings: list[CodeFinding], jira_base_url: str,
                                jira_email: str, jira_api_key: str, jira_domain: str):
        """Create summary ticket for multiple findings."""
        by_type = {}
        for f in findings:
            key = f.finding_type.value
            by_type.setdefault(key, []).append(f)

        summary_lines = [f"Weekly Deep Scan found {len(findings)} issues requiring review:\n"]
        for ftype, items in by_type.items():
            summary_lines.append(f"\n{ftype.upper()} ({len(items)}):")
            for item in items[:3]:
                summary_lines.append(f"  - {item.file_path}:{item.line_start} - {item.title}")
            if len(items) > 3:
                summary_lines.append(f"  ... and {len(items) - 3} more")

        summary_lines.append("\n\nThese findings require deep reasoning analysis.")
        summary_lines.append("Full results saved to weekly scan results directory.")

        payload = {
            "fields": {
                "project": {"key": self.config["jira"]["project_key"]},
                "summary": f"[Deep] Weekly Scan: {len(findings)} issues - review needed",
                "description": {
                    "type": "doc",
                    "version": 1,
                    "content": [{"type": "paragraph", "content": [{"type": "text", "text": "\n".join(summary_lines)}]}]
                },
                "issuetype": {"name": "Task"},
                "priority": {"name": "High"},
                "labels": self.config["jira"]["labels"] + ["needs-review"]
            }
        }

        try:
            response = requests.post(
                f"{jira_base_url}/issue",
                json=payload,
                auth=(jira_email, jira_api_key),
                headers={"Content-Type": "application/json", "Accept": "application/json"}
            )

            if response.status_code == 201:
                issue_key = response.json().get("key")
                logger.info(f"Created summary ticket: {issue_key}")
            else:
                logger.warning(f"Failed to create summary ticket: {response.status_code}")

        except Exception as e:
            logger.error(f"JIRA API error: {e}")

    def save_results(self, results: list[ScanResult]):
        """Save scan results to disk."""
        results_dir = Path(self.config["output"]["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = results_dir / f"weekly_scan_{timestamp}.json"

        output = {
            "timestamp": timestamp,
            "scan_type": "weekly_deep",
            "model": self.model,
            "total_findings": sum(len(r.findings) for r in results),
            "repositories": [r.model_dump() for r in results]
        }

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2, default=str)

        logger.info(f"Results saved to {output_file}")
        self._cleanup_old_results(results_dir)

    def _cleanup_old_results(self, results_dir: Path):
        """Keep only the last N results."""
        keep_count = self.config["output"]["keep_results"]
        result_files = sorted(results_dir.glob("weekly_scan_*.json"), reverse=True)

        for old_file in result_files[keep_count:]:
            old_file.unlink()
            logger.debug(f"Removed old result: {old_file}")

    def run(self):
        """Main entry point - run weekly deep scan."""
        scan_start_time = time.time()
        tickets_created = 0

        console.print("[bold magenta]Weekly Deep Scanner Starting[/bold magenta]")
        console.print(f"Model: {self.model}")
        console.print(f"Max files: {self.max_files}")

        if not self.check_ollama_health():
            console.print("[bold red]ERROR: Ollama not available or model not loaded[/bold red]")
            console.print(f"Ensure Ollama is running and {self.model} is pulled")
            return

        console.print("[green]Ollama health check passed[/green]")

        results = []

        repos = sorted(
            self.config["repositories"],
            key=lambda r: r.get("priority", 99)
        )

        for repo_config in repos:
            if len(self.files_scanned) >= self.max_files:
                break

            result = self.scan_repository(repo_config)
            results.append(result)

            console.print(f"[cyan]{repo_config['name']}[/cyan]: "
                         f"{len(result.findings)} findings in {result.duration_seconds:.1f}s")

        self.save_results(results)

        all_findings = [f for r in results for f in r.findings]
        if all_findings:
            self.create_jira_tickets(all_findings)
            max_tickets = self.config["jira"].get("max_tickets_per_run", 5)
            review_threshold = self.config["jira"].get("review_threshold", 3)
            if len(all_findings) > review_threshold:
                tickets_created = 1
            else:
                tickets_created = min(len(all_findings), max_tickets)

        total_duration = time.time() - scan_start_time

        console.print(f"\n[bold magenta]Weekly Deep Scan Complete![/bold magenta]")
        console.print(f"Files scanned: {len(self.files_scanned)}")
        console.print(f"Total findings: {len(all_findings)}")
        console.print(f"Duration: {total_duration / 60:.1f} minutes")

        if self.dedup_enabled:
            stats = self.deduplicator.get_stats()
            console.print(f"\n[bold cyan]Deduplication Stats:[/bold cyan]")
            console.print(f"  Total tracked: {stats.get('total', 0)}")
            console.print(f"  With tickets: {stats.get('with_tickets', 0)}")

            scan_stats = self.deduplicator.get_scan_stats()
            console.print(f"\n[bold cyan]File Scan Tracking:[/bold cyan]")
            console.print(f"  Total files scanned (all time): {scan_stats.get('total_scanned', 0)}")
            console.print(f"  Scanned last 7 days: {scan_stats.get('scanned_last_7_days', 0)}")
            if scan_stats.get('avg_scan_duration'):
                console.print(f"  Avg scan duration: {scan_stats['avg_scan_duration']:.1f}s")
            console.print(f"  Rescan after: {self.rescan_after_days} days")

            cleanup_days = self.config.get("dedup", {}).get("cleanup_days", 60)
            self.deduplicator.cleanup_resolved(days_old=cleanup_days)

        if self.email_enabled:
            console.print(f"\n[bold cyan]Sending Email Reports...[/bold cyan]")
            try:
                if self.send_daily_report:
                    status = self.email_reporter.send_daily_report(
                        scan_type="weekly-deep",
                        files_scanned=len(self.files_scanned),
                        duration_seconds=total_duration,
                        tickets_created=tickets_created
                    )
                    if status:
                        console.print(f"  Daily report sent (status: {status})")

                if self.send_weekly_overview:
                    status = self.email_reporter.send_weekly_overview()
                    if status:
                        console.print(f"  Weekly overview sent (status: {status})")
            except Exception as e:
                console.print(f"[red]Email send failed: {e}[/red]")


def main():
    scanner = WeeklyDeepScanner()
    scanner.run()


if __name__ == "__main__":
    main()
