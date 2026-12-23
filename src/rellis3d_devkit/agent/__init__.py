"""AI agent integrations (MCP server and skills/plugin installer) for RELLIS-3D."""

from rellis3d_devkit.agent.installer import install_agent_skills
from rellis3d_devkit.agent.mcp_server import (
    create_mcp_server,
    default_mcp_config,
    inspect_local_dataset,
    run_mcp_stdio,
)

__all__ = [
    "create_mcp_server",
    "default_mcp_config",
    "inspect_local_dataset",
    "install_agent_skills",
    "run_mcp_stdio",
]
