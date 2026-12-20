import json


def resolve_exec_options(args):
    """Merge ``-e/--exec_options`` JSON with ``-non`` (noise_model=None).

    ``-non`` must not discard options supplied through ``-e``.
    """

    raw = getattr(args, "exec_options", None)
    try:
        opts = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid -e/--exec_options JSON: {exc}") from exc
    if not isinstance(opts, dict):
        raise SystemExit("-e/--exec_options must be a JSON object")
    if getattr(args, "nonoise", False):
        opts["noise_model"] = None
    return opts or None
