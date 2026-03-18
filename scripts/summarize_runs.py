#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--payload", required=True)
    args = parser.parse_args()

    payload_path = Path(args.payload)
    manifest_path = Path(args.manifest)
    payload = json.loads(payload_path.read_text())

    manifest = dict(payload)
    manifest["manifest_generated_at"] = datetime.now().isoformat()
    manifest["created_from"] = str(payload_path)
    manifest["success"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
