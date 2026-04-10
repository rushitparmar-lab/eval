"""Tool registry loader for managing tool metadata from JSON files."""

import json
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ToolInfo:
    """Container for tool metadata."""
    name: str
    description: str
    category: str

    @classmethod
    def from_dict(cls, data: dict) -> 'ToolInfo':
        """Create ToolInfo from dictionary."""
        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            category=data.get("category", "")
        )


class ToolRegistry:
    """Manages tool registry loaded from JSON files."""

    def __init__(self, registry_path: Optional[str] = None):
        """
        Initialize tool registry.

        Args:
            registry_path: Path to JSON tool registry file (optional)
        """
        self.tools: Dict[str, ToolInfo] = {}
        if registry_path:
            self.load_from_file(registry_path)

    def load_from_file(self, file_path: str) -> None:
        """
        Load tool registry from JSON file.

        Expected JSON format:
        {
          "search_tool": {
            "name": "search_tool",
            "description": "Searches database for information",
            "category": "data"
          },
          "summarize_tool": {
            "name": "summarize_tool",
            "description": "Creates summaries of data",
            "category": "output"
          }
        }

        Args:
            file_path: Path to JSON file
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            self.tools = {}
            for tool_name, tool_data in data.items():
                if isinstance(tool_data, dict):
                    self.tools[tool_name] = ToolInfo.from_dict(tool_data)
                else:
                    # Handle simple string format as fallback
                    self.tools[tool_name] = ToolInfo(
                        name=tool_name,
                        description=str(tool_data),
                        category="unknown"
                    )

        except FileNotFoundError:
            raise FileNotFoundError(f"Tool registry file not found: {file_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in tool registry file: {e}")

    def load_from_dict(self, data: dict) -> None:
        """
        Load tool registry from dictionary.

        Args:
            data: Dictionary containing tool registry data
        """
        self.tools = {}
        for tool_name, tool_data in data.items():
            if isinstance(tool_data, dict):
                self.tools[tool_name] = ToolInfo.from_dict(tool_data)
            else:
                self.tools[tool_name] = ToolInfo(
                    name=tool_name,
                    description=str(tool_data),
                    category="unknown"
                )

    def get_tool_info(self, tool_name: str) -> Optional[ToolInfo]:
        """
        Get information about a specific tool.

        Args:
            tool_name: Name of the tool

        Returns:
            ToolInfo if found, None otherwise
        """
        return self.tools.get(tool_name)

    def get_all_tools(self) -> Dict[str, ToolInfo]:
        """Get all tools in the registry."""
        return self.tools.copy()

    def get_tools_by_category(self, category: str) -> List[ToolInfo]:
        """
        Get all tools in a specific category.

        Args:
            category: Category name

        Returns:
            List of ToolInfo objects
        """
        return [tool for tool in self.tools.values() if tool.category == category]

    def has_tool(self, tool_name: str) -> bool:
        """Check if a tool exists in the registry."""
        return tool_name in self.tools

    def validate_tools(self, tool_names: List[str]) -> Dict[str, bool]:
        """
        Validate if tool names exist in registry.

        Args:
            tool_names: List of tool names to validate

        Returns:
            Dictionary mapping tool names to existence status
        """
        return {tool_name: self.has_tool(tool_name) for tool_name in tool_names}

    def get_registry_stats(self) -> dict:
        """
        Get statistics about the tool registry.

        Returns:
            Dictionary with registry statistics
        """
        categories = {}
        for tool in self.tools.values():
            categories[tool.category] = categories.get(tool.category, 0) + 1

        return {
            "total_tools": len(self.tools),
            "categories": categories,
            "tool_names": list(self.tools.keys())
        }

    def export_to_file(self, file_path: str) -> None:
        """
        Export tool registry to JSON file.

        Args:
            file_path: Output file path
        """
        data = {}
        for tool_name, tool_info in self.tools.items():
            data[tool_name] = {
                "name": tool_info.name,
                "description": tool_info.description,
                "category": tool_info.category
            }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)