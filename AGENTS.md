# AI Agent Instructions — AudioToText

## Mandatory Knowledge Base Protocol

1. **Pre-Change Inspection**: Always inspect `knowledge/index.yaml` and relevant knowledge units (`ARCH-*`, `PROD-*`, `DEV-*`, `ADR-*`) before designing, planning, or modifying any code or configuration.
2. **Ground Decisions in Standards**: Follow the approved rules in `knowledge/`, especially `ARCH-001` (100% local offline inference, no external audio APIs).
3. **Post-Change Synchronization**: After any code, route, schema, or UI change, update the relevant knowledge units in `knowledge/` and `knowledge/index.yaml`, then run `akbo validate .` (or `akbo_validate` MCP tool).
4. **AKBO CLI & MCP**: Use `akbo context <target>`, `akbo invariants .`, or the `akbo` MCP tools before editing files.
