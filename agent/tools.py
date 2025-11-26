"""Tool implementations for the code scanner agent."""

import subprocess
from pathlib import Path
from typing import Optional


class ScannerTools:
    """Tools available to the LLM agent for code analysis."""

    def __init__(self, projects_root: str = "/projects"):
        self.projects_root = Path(projects_root)

    def read_file(
        self,
        file_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        max_lines: int = 200
    ) -> dict:
        """Read contents of a file."""
        try:
            full_path = self.projects_root / file_path.lstrip("/")
            if not full_path.exists():
                return {"error": f"File not found: {file_path}"}

            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

            total_lines = len(lines)

            # Apply line range
            if start_line is not None:
                start_idx = max(0, start_line - 1)
            else:
                start_idx = 0

            if end_line is not None:
                end_idx = min(total_lines, end_line)
            else:
                end_idx = min(start_idx + max_lines, total_lines)

            selected_lines = lines[start_idx:end_idx]

            # Format with line numbers
            content = ""
            for i, line in enumerate(selected_lines, start=start_idx + 1):
                content += f"{i:4d} | {line}"

            return {
                "file_path": file_path,
                "total_lines": total_lines,
                "showing_lines": f"{start_idx + 1}-{end_idx}",
                "content": content
            }

        except Exception as e:
            return {"error": str(e)}

    def grep(
        self,
        pattern: str,
        path: str,
        file_pattern: Optional[str] = None,
        context_lines: int = 2,
        max_results: int = 20
    ) -> dict:
        """Search for pattern in files using ripgrep."""
        try:
            full_path = self.projects_root / path.lstrip("/")
            if not full_path.exists():
                return {"error": f"Path not found: {path}"}

            cmd = ["rg", "--line-number", f"--context={context_lines}"]

            if file_pattern:
                cmd.extend(["--glob", file_pattern])

            cmd.extend([pattern, str(full_path)])

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )

            if result.returncode == 1:  # No matches
                return {"matches": [], "pattern": pattern}

            if result.returncode != 0:
                return {"error": result.stderr}

            # Parse and limit results
            lines = result.stdout.strip().split("\n")
            if len(lines) > max_results * 5:  # Rough estimate with context
                lines = lines[:max_results * 5]
                truncated = True
            else:
                truncated = False

            return {
                "pattern": pattern,
                "path": path,
                "matches": "\n".join(lines),
                "truncated": truncated
            }

        except subprocess.TimeoutExpired:
            return {"error": "Search timed out"}
        except Exception as e:
            return {"error": str(e)}

    def list_files(
        self,
        path: str,
        pattern: Optional[str] = None,
        max_files: int = 100
    ) -> dict:
        """List files in a directory."""
        try:
            full_path = self.projects_root / path.lstrip("/")
            if not full_path.exists():
                return {"error": f"Path not found: {path}"}

            if pattern:
                files = list(full_path.glob(pattern))
            else:
                files = list(full_path.rglob("*"))

            # Filter to files only and limit
            files = [f for f in files if f.is_file()][:max_files]

            # Make paths relative
            relative_files = [str(f.relative_to(self.projects_root)) for f in files]

            return {
                "path": path,
                "pattern": pattern,
                "files": relative_files,
                "count": len(relative_files),
                "truncated": len(files) >= max_files
            }

        except Exception as e:
            return {"error": str(e)}

    def get_file_info(self, file_path: str) -> dict:
        """Get metadata about a file."""
        try:
            full_path = self.projects_root / file_path.lstrip("/")
            if not full_path.exists():
                return {"error": f"File not found: {file_path}"}

            stat = full_path.stat()

            # Count lines
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                line_count = sum(1 for _ in f)

            return {
                "file_path": file_path,
                "size_bytes": stat.st_size,
                "line_count": line_count,
                "extension": full_path.suffix,
                "name": full_path.name
            }

        except Exception as e:
            return {"error": str(e)}

    def execute_tool(self, tool_name: str, arguments: dict) -> dict:
        """Execute a tool by name with arguments."""
        tool_map = {
            "read_file": self.read_file,
            "grep": self.grep,
            "list_files": self.list_files,
            "get_file_info": self.get_file_info,
        }

        if tool_name not in tool_map:
            return {"error": f"Unknown tool: {tool_name}"}

        return tool_map[tool_name](**arguments)
