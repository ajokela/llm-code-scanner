"""Main code scanner agent using vLLM + Outlines for structured outputs."""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from openai import OpenAI
from pydantic import ValidationError
from rich.console import Console
from rich.logging import RichHandler
from tenacity import retry, stop_after_attempt, wait_exponential

from .schemas import CodeFinding, FindingType, ScanResult, Severity, ToolCall
from .tools import ScannerTools
from .dedup import FindingDeduplicator, FindingStatus
from .email_reporter import EmailReporter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("scanner")
console = Console()


class CodeScanner:
    """Agent that scans code for bugs and issues using an LLM."""

    def __init__(self, config_path: str = None):
        # Default config path handling
        if config_path is None:
            local_config = Path(__file__).parent.parent / "config" / "scanner_config.yaml"
            if local_config.exists():
                config_path = str(local_config)
            else:
                config_path = "/app/config/scanner_config.yaml"

        self.config = self._load_config(config_path)

        # Projects root from config or environment
        projects_root = os.getenv("PROJECTS_ROOT", self.config.get("projects_root", "/projects"))
        self.tools = ScannerTools(projects_root=projects_root)

        # Connect to vLLM with OpenAI-compatible API
        vllm_host = os.getenv("VLLM_HOST", self.config["vllm"]["host"])
        vllm_port = os.getenv("VLLM_PORT", self.config["vllm"]["port"])
        self.client = OpenAI(
            base_url=f"http://{vllm_host}:{vllm_port}/v1",
            api_key="not-needed"  # vLLM doesn't require auth
        )
        self.model = self.config["vllm"]["model"]

        # Load prompts
        self.system_prompt = self._load_prompt("system.txt")
        self.analysis_prompt = self._load_prompt("analysis.txt")

        # State
        self.findings: list[CodeFinding] = []
        self.files_scanned: set[str] = set()
        self.iteration_count = 0
        self.max_iterations = int(os.getenv("MAX_ITERATIONS", self.config["schedule"]["max_iterations"]))

        # Deduplication
        dedup_db = self.config.get("dedup", {}).get("db_path", "data/findings.db")
        self.deduplicator = FindingDeduplicator(db_path=dedup_db)
        self.dedup_enabled = self.config.get("dedup", {}).get("enabled", True)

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
        self.send_weekly_overview = email_config.get("send_weekly_overview", False)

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

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _call_llm(self, messages: list[dict], json_schema: Optional[dict] = None) -> str:
        """Call the LLM with optional JSON schema for structured output."""
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
        }

        # Use guided decoding if schema provided
        if json_schema:
            kwargs["extra_body"] = {
                "guided_json": json_schema,
                "guided_decoding_backend": "outlines"
            }

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def _get_tool_call(self, context: str) -> Optional[ToolCall]:
        """Get structured tool call from LLM."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"""Based on the current context, decide what tool to use next.

Context:
{context}

Available tools:
- read_file: Read a file's contents. Args: file_path (str), start_line (int, optional), end_line (int, optional)
- grep: Search for patterns. Args: pattern (str), path (str), file_pattern (str, optional)
- list_files: List files in directory. Args: path (str), pattern (str, optional)
- get_file_info: Get file metadata. Args: file_path (str)
- report_finding: Report a bug/issue found. Args: (see finding schema)
- done: Finish scanning this file/directory

Return a JSON object with 'tool' and 'arguments' fields."""}
        ]

        schema = ToolCall.model_json_schema()
        response = self._call_llm(messages, json_schema=schema)

        try:
            data = json.loads(response)
            return ToolCall(**data)
        except (json.JSONDecodeError, ValidationError) as e:
            logger.warning(f"Failed to parse tool call: {e}")
            return None

    def _analyze_code(self, file_path: str, content: str) -> list[CodeFinding]:
        """Analyze code content for issues."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"""{self.analysis_prompt}

File: {file_path}

```
{content}
```

Analyze this code for:
1. Bugs and logic errors
2. Performance issues
3. Security vulnerabilities
4. Code quality problems

Return a JSON array of findings. Each finding must have:
- file_path: string
- line_start: number
- line_end: number or null
- finding_type: "bug" | "performance" | "security" | "code_quality" | "potential_issue"
- severity: "critical" | "high" | "medium" | "low" | "info"
- title: string (max 100 chars)
- description: string
- suggestion: string or null
- confidence: number 0-1
- code_snippet: string or null

If no issues found, return an empty array: []"""}
        ]

        # Schema for array of findings
        schema = {
            "type": "array",
            "items": CodeFinding.model_json_schema()
        }

        response = self._call_llm(messages, json_schema=schema)

        try:
            data = json.loads(response)
            findings = []
            for item in data:
                try:
                    finding = CodeFinding(**item)
                    findings.append(finding)
                except ValidationError as e:
                    logger.warning(f"Invalid finding: {e}")
            return findings
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse findings: {e}")
            return []

    def scan_file(self, file_path: str) -> list[CodeFinding]:
        """Scan a single file for issues."""
        if file_path in self.files_scanned:
            return []

        logger.info(f"Scanning: {file_path}")
        self.files_scanned.add(file_path)

        # Read the file
        result = self.tools.read_file(file_path, max_lines=500)
        if "error" in result:
            logger.warning(f"Could not read {file_path}: {result['error']}")
            return []

        # Analyze
        findings = self._analyze_code(file_path, result["content"])

        # Filter by confidence threshold
        threshold = self.config["jira"]["confidence_threshold"]
        findings = [f for f in findings if f.confidence >= threshold]

        self.findings.extend(findings)
        return findings

    def scan_repository(self, repo_config: dict) -> ScanResult:
        """Scan an entire repository."""
        start_time = time.time()
        repo_name = repo_config["name"]
        repo_path = repo_config["path"]

        logger.info(f"Starting scan of {repo_name}")

        # Get list of files to scan
        files_to_scan = []
        for pattern in repo_config.get("scan_patterns", ["**/*"]):
            result = self.tools.list_files(repo_path, pattern=pattern)
            if "files" in result:
                files_to_scan.extend(result["files"])

        # Remove duplicates and excluded patterns
        files_to_scan = list(set(files_to_scan))
        exclude_patterns = repo_config.get("exclude_patterns", [])
        for exclude in exclude_patterns:
            files_to_scan = [f for f in files_to_scan if exclude.replace("**", "") not in f]

        logger.info(f"Found {len(files_to_scan)} files to scan")

        # Scan files until max iterations
        repo_findings = []
        for file_path in files_to_scan:
            if self.iteration_count >= self.max_iterations:
                logger.warning("Max iterations reached, stopping scan")
                break

            self.iteration_count += 1
            findings = self.scan_file(file_path)
            repo_findings.extend(findings)

            # Cooldown between files
            time.sleep(self.config["schedule"]["cooldown_seconds"])

        duration = time.time() - start_time

        return ScanResult(
            repository=repo_name,
            files_scanned=len(self.files_scanned),
            findings=repo_findings,
            duration_seconds=duration,
            iterations_used=self.iteration_count
        )

    def create_jira_tickets(self, findings: list[CodeFinding]):
        """Create JIRA tickets for findings using JIRA API v3."""
        if not self.config["jira"]["enabled"]:
            return

        import requests

        jira_domain = os.getenv("JIRA_DOMAIN")
        jira_email = os.getenv("JIRA_EMAIL")
        jira_api_key = os.getenv("JIRA_API_KEY")

        if not all([jira_domain, jira_email, jira_api_key]):
            logger.warning("JIRA credentials not configured (need JIRA_DOMAIN, JIRA_EMAIL, and JIRA_API_KEY)")
            return

        jira_base_url = f"https://{jira_domain}/rest/api/3"

        # Safety limits
        max_tickets = self.config["jira"].get("max_tickets_per_run", 10)
        review_threshold = self.config["jira"].get("review_threshold", 5)
        ticket_delay = self.config["jira"].get("ticket_delay_seconds", 2)

        # Filter duplicates using deduplication system
        if self.dedup_enabled:
            new_findings, duplicates = self.deduplicator.filter_duplicates(findings)
            if duplicates:
                logger.info(f"Skipped {len(duplicates)} duplicate findings (already tracked)")
            # Track all findings (updates last_seen for duplicates)
            for finding in findings:
                self.deduplicator.track_finding(finding)
            findings = new_findings

        if not findings:
            logger.info("No new findings to create tickets for")
            return

        # If too many findings, create a summary ticket instead
        if len(findings) > review_threshold:
            logger.warning(f"Found {len(findings)} issues - creating summary ticket for manual review")
            self._create_summary_ticket(findings, jira_base_url, jira_email, jira_api_key, jira_domain)
            return

        tickets_created = 0
        for finding in findings:
            if tickets_created >= max_tickets:
                logger.warning(f"Reached max ticket limit ({max_tickets}), skipping remaining findings")
                break
            # Map severity to JIRA priority
            priority_map = {
                Severity.CRITICAL: "Highest",
                Severity.HIGH: "High",
                Severity.MEDIUM: "Medium",
                Severity.LOW: "Low",
                Severity.INFO: "Lowest"
            }

            # Map finding type to JIRA issue type
            issue_type = "Bug" if finding.finding_type == FindingType.BUG else "Task"

            # Build description text
            desc_text = f"Auto-detected by Code Scanner\n\nFile: {finding.file_path}\nLines: {finding.line_start}-{finding.line_end or finding.line_start}\nType: {finding.finding_type.value}\nConfidence: {finding.confidence:.0%}\n\nDescription:\n{finding.description}"
            if finding.suggestion:
                desc_text += f"\n\nSuggested Fix:\n{finding.suggestion}"
            if finding.code_snippet:
                desc_text += f"\n\nCode Snippet:\n{finding.code_snippet}"

            payload = {
                "fields": {
                    "project": {"key": self.config["jira"]["project_key"]},
                    "summary": f"[Scanner] {finding.title}",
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
                    # Mark finding as ticketed in dedup database
                    if self.dedup_enabled:
                        self.deduplicator.mark_ticketed(finding, issue_key)
                    tickets_created += 1
                    time.sleep(ticket_delay)  # Rate limit protection
                else:
                    logger.warning(f"Failed to create ticket: {response.status_code}")
                    logger.warning(f"  Response: {response.text[:500]}")

            except Exception as e:
                logger.error(f"JIRA API error: {e}")

        logger.info(f"Created {tickets_created} JIRA tickets")

    def _create_summary_ticket(self, findings: list[CodeFinding], jira_base_url: str,
                                jira_email: str, jira_api_key: str, jira_domain: str):
        """Create a single summary ticket when too many findings are detected."""
        import requests

        # Group findings by type
        by_type = {}
        for f in findings:
            key = f.finding_type.value
            by_type.setdefault(key, []).append(f)

        # Build summary
        summary_lines = [f"Code Scanner found {len(findings)} issues requiring review:\n"]
        for ftype, items in by_type.items():
            summary_lines.append(f"\n{ftype.upper()} ({len(items)}):")
            for item in items[:5]:  # Show first 5 of each type
                summary_lines.append(f"  - {item.file_path}:{item.line_start} - {item.title}")
            if len(items) > 5:
                summary_lines.append(f"  ... and {len(items) - 5} more")

        summary_lines.append("\n\nFull results saved to scan results directory.")

        payload = {
            "fields": {
                "project": {"key": self.config["jira"]["project_key"]},
                "summary": f"[Scanner] {len(findings)} issues found - manual review needed",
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
                logger.info(f"  URL: https://{jira_domain}/browse/{issue_key}")
            else:
                logger.warning(f"Failed to create summary ticket: {response.status_code}")

        except Exception as e:
            logger.error(f"JIRA API error creating summary: {e}")

    def save_results(self, results: list[ScanResult]):
        """Save scan results to disk."""
        results_dir = Path(self.config["output"]["results_dir"])
        results_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = results_dir / f"scan_{timestamp}.json"

        output = {
            "timestamp": timestamp,
            "total_findings": sum(len(r.findings) for r in results),
            "repositories": [r.model_dump() for r in results]
        }

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2, default=str)

        logger.info(f"Results saved to {output_file}")

        # Cleanup old results
        self._cleanup_old_results(results_dir)

    def _cleanup_old_results(self, results_dir: Path):
        """Keep only the last N results."""
        keep_count = self.config["output"]["keep_results"]
        result_files = sorted(results_dir.glob("scan_*.json"), reverse=True)

        for old_file in result_files[keep_count:]:
            old_file.unlink()
            logger.debug(f"Removed old result: {old_file}")

    def run(self):
        """Main entry point - scan all configured repositories."""
        console.print("[bold green]Code Scanner Agent Starting[/bold green]")
        console.print(f"Max iterations: {self.max_iterations}")
        console.print(f"Model: {self.model}")

        start_time = time.time()
        results = []

        for repo_config in self.config["repositories"]:
            if self.iteration_count >= self.max_iterations:
                break

            result = self.scan_repository(repo_config)
            results.append(result)

            console.print(f"[cyan]{repo_config['name']}[/cyan]: "
                         f"{len(result.findings)} findings in {result.duration_seconds:.1f}s")

        # Save results
        self.save_results(results)

        # Create JIRA tickets
        all_findings = [f for r in results for f in r.findings]
        if all_findings:
            self.create_jira_tickets(all_findings)

        console.print(f"\n[bold green]Scan complete![/bold green]")
        console.print(f"Files scanned: {len(self.files_scanned)}")
        console.print(f"Total findings: {len(all_findings)}")
        console.print(f"Iterations used: {self.iteration_count}/{self.max_iterations}")

        # Print dedup stats and cleanup
        if self.dedup_enabled:
            stats = self.deduplicator.get_stats()
            console.print(f"\n[bold cyan]Deduplication Stats:[/bold cyan]")
            console.print(f"  Total tracked findings: {stats.get('total', 0)}")
            console.print(f"  With JIRA tickets: {stats.get('with_tickets', 0)}")
            console.print(f"  New in last 7 days: {stats.get('new_last_7_days', 0)}")
            by_status = stats.get('by_status', {})
            if by_status:
                console.print(f"  By status: {by_status}")

            # Cleanup old resolved findings
            cleanup_days = self.config.get("dedup", {}).get("cleanup_days", 30)
            self.deduplicator.cleanup_resolved(days_old=cleanup_days)

        # Send email reports
        total_duration = time.time() - start_time
        if self.email_enabled:
            console.print(f"\n[bold cyan]Sending Email Reports...[/bold cyan]")
            try:
                if self.send_daily_report:
                    status = self.email_reporter.send_daily_report(
                        scan_type="nightly",
                        files_scanned=len(self.files_scanned),
                        duration_seconds=total_duration,
                        tickets_created=len(all_findings)
                    )
                    if status:
                        console.print(f"  Daily report sent (status: {status})")
                    else:
                        console.print("  [yellow]Daily report not sent (check SENDGRID_API_KEY)[/yellow]")

                if self.send_weekly_overview:
                    status = self.email_reporter.send_weekly_overview()
                    if status:
                        console.print(f"  Weekly overview sent (status: {status})")
                    else:
                        console.print("  [yellow]Weekly overview not sent (check SENDGRID_API_KEY)[/yellow]")
            except Exception as e:
                console.print(f"[red]Email send failed: {e}[/red]")


def main():
    scanner = CodeScanner()
    scanner.run()


if __name__ == "__main__":
    main()
